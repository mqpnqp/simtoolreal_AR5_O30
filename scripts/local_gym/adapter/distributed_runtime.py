"""Four isolated CUDA workers, native SAPG gradient reductions, sharded state."""
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
import smoke_runtime as smoke

ROOT = Path(os.environ['SIMTOOLREAL_DISTRIBUTED_DIR'])


def model_hash(agent):
    digest = hashlib.sha256()
    for module in (agent.model, agent.central_value_net.model):
        for name, parameter in module.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def synchronized_models(agent, initial=False):
    # Initial parameters must match despite different environment seeds. Normalizer
    # buffers subsequently use rank 0 as the canonical inference statistics.
    for module in (agent.model, agent.central_value_net.model):
        tensors = module.state_dict().values() if initial else module.buffers()
        for tensor in tensors:
            dist.broadcast(tensor, 0)


def publish_checkpoint(agent):
    record = agent._linker_last_record
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, dict(rank=dist.get_rank(), checkpoint=record,
                                      parameters_sha256=model_hash(agent)))
    assert len({r['parameters_sha256'] for r in records}) == 1, 'Distributed parameters diverged'
    assert all(r['checkpoint']['epoch'] == agent.epoch_num for r in records)
    if dist.get_rank() == 0:
        result = dict(epoch=agent.epoch_num, frame=agent.frame, world_size=4,
                      total_environments=24576, per_rank_environments=6144,
                      ranks=records, timestamp=time.time())
        smoke.json_save(ROOT/'latest_checkpoint.json', result)
        smoke.json_save(ROOT/('checkpoint_epoch_%08d.json' % agent.epoch_num), result)
        # Keep five complete shard sets; never delete the currently published set.
        manifests = sorted(ROOT.glob('checkpoint_epoch_*.json'))
        for old in manifests[:-5]:
            previous = json.loads(old.read_text())
            for rank in previous['ranks']:
                Path(rank['checkpoint']['path']).unlink(missing_ok=True)
            old.unlink()
    dist.barrier()


def install():
    smoke.install()
    from rl_games.algos_torch.a2c_continuous import A2CAgent
    original_set = A2CAgent.set_full_state_weights

    def set_state(self, state, set_epoch=True):
        original_set(self, state, set_epoch)
        # Verify every explicit learning/task field before any further env step.
        from resume_state import capture
        restored = self.get_full_state_weights()
        def equal(a, b):
            if torch.is_tensor(a):
                return torch.equal(a.to(b.device), b)
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
            if isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
            import numpy as np
            if isinstance(a, np.ndarray):
                return np.array_equal(a, b)
            return a == b
        keys = ['model', 'assymetric_vf_nets', 'optimizer', 'scaler', 'rnn_states',
                'env_state', 'obs', 'dones', 'current_rewards', 'current_lengths',
                'current_shaped_rewards', 'trackers', 'gym_l40_resume']
        results = {key: equal(state[key], restored[key]) for key in keys}
        results['extra_environment'] = equal(state['linker_full_resume_v1']['env'], capture(self)['env'])
        assert all(results.values()), results
        smoke.json_save(smoke.REPORT/'restore_verification.json',
                        dict(epoch=self.epoch_num, checks=results, status='PASS'))
    A2CAgent.set_full_state_weights = set_state

    def train(self):
        self.init_tensors()
        self.obs = self.env_reset() if self.obs is None else self.obs_to_tensors(self.obs)
        self.curr_frames = self.batch_size_envs
        synchronized_models(self, initial=True)
        if dist.get_rank() == 0:
            smoke.json_save(ROOT/'training_started.json', dict(timestamp=time.time(),
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                resumed_epoch=self.epoch_num, target_epoch=self.max_epochs,
                total_environments=24576, gpu_count=4))
        while self.max_epochs == -1 or self.epoch_num < self.max_epochs:
            self.update_epoch()
            started = time.monotonic()
            result = self.train_epoch()
            self.dataset.update_values_dict(None)
            self.frame = self.epoch_num * smoke.TRANSITIONS
            synchronized_models(self)
            stop = torch.tensor(int((ROOT/'STOP').exists()), device=self.ppo_device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                self.max_epochs = self.epoch_num
            smoke.finish_epoch(self, result)
            if self._linker_last_record.get('epoch') == self.epoch_num:
                publish_checkpoint(self)
            # Small summaries only; full simulator state never goes through collectives.
            summary = torch.tensor([float(self.game_rewards.get_mean()[0]) if self.game_rewards.current_size else 0.,
                float(self.game_rewards.current_size),
                float(self.vec_env.env.successes.float().mean()),
                self._smoke_actor_steps, self._smoke_critic_steps,
                time.monotonic()-started], device=self.ppo_device, dtype=torch.float64)
            summaries = [torch.empty_like(summary) for _ in range(4)]
            dist.all_gather(summaries, summary)
            if dist.get_rank() == 0:
                rows = [x.cpu().tolist() for x in summaries]
                elapsed = max(x[5] for x in rows)
                smoke.json_save(ROOT/'status.json', dict(epoch=self.epoch_num, frame=self.frame,
                    status='complete' if self.max_epochs != -1 and self.epoch_num >= self.max_epochs else 'running',
                    timestamp=time.time(), epoch_wall_seconds=elapsed,
                    transitions_per_second=smoke.TRANSITIONS/elapsed,
                    rank_summaries=rows, last_checkpoint_epoch=self._linker_last_record.get('epoch')))
                print('DISTRIBUTED_EPOCH', self.epoch_num, 'FPS', smoke.TRANSITIONS/elapsed, flush=True)
        dist.barrier()
        if self.writer is not None:
            self.writer.close()
        dist.destroy_process_group()
        return self.last_mean_rewards, self.epoch_num
    A2CAgent.train = train
