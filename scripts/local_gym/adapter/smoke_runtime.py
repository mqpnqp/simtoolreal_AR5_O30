import os
"""Opt-in observation/checkpoint hooks; native losses and update order are unchanged."""
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from checkpoint_io import atomic_checkpoint, finite_tensors
from memory_log import REPORT, append_csv, snapshot

CHECKPOINTS = (Path(os.environ['SIMTOOLREAL_RUN_DIR']) / 'checkpoints')
AMP_EVENTS = []
N_ENVS = int(os.environ.get('LINKER_NUM_ENVS', '24576'))
BLOCK = N_ENVS // 6
TRANSITIONS = N_ENVS * 16 * int(os.environ.get('SIMTOOLREAL_WORLD_SIZE', '1'))
LONG = os.environ.get('GYM_LINKER_INTERVAL') == '1'


def json_save(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary,path)


def restore_extra(agent, state):
    extra = state['gym_l40_resume']
    cv = agent.central_value_net
    cv.optimizer.load_state_dict(extra['critic_optimizer'])
    cv.epoch_num, cv.frame, cv.lr = extra['critic_epoch'], extra['critic_frame'], extra['critic_lr']
    cv.scheduler.__dict__.update(extra['critic_scheduler'])
    agent.scheduler.__dict__.update(extra['actor_scheduler'])
    agent.last_lr, agent.entropy_coef = extra['last_lr'], extra['entropy_coef']
    random.setstate(extra['python_rng'])
    np.random.set_state(extra['numpy_rng'])
    torch.set_rng_state(extra['torch_rng'].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in extra['cuda_rng']])


def finish_epoch(agent, ret):
    epoch = agent.epoch_num
    assert agent._smoke_completed_epoch == epoch
    assert epoch >= 1 and (agent.max_epochs == -1 or epoch <= agent.max_epochs)
    assert agent.frame == epoch*TRANSITIONS
    assert agent._smoke_actor_steps > 0 and agent._smoke_critic_steps > 0
    memory = snapshot('P10_epoch_%04d_end' % epoch)
    elapsed = agent._linker_elapsed_base+time.monotonic()-agent._linker_started
    from checkpoint_policy import decision
    due,stop = decision(elapsed,agent._linker_last_saved,(REPORT/'STOP').exists()) if LONG else (True,False)
    interval = int(os.environ.get('SIMTOOLREAL_SAVE_EPOCHS', '1'))
    if os.environ.get('SIMTOOLREAL_DISTRIBUTED') == '1':
        due = epoch % interval == 0 or (agent.max_epochs != -1 and epoch >= agent.max_epochs)
    record = dict(size_bytes=None, sha256=None)
    if due:
        agent._linker_last_saved = elapsed
        record = agent.save(str(CHECKPOINTS/('checkpoint_epoch_%08d' % epoch)))
        manifest_path = REPORT/'checkpoint_manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
        manifest.append(record)
        json_save(manifest_path, manifest)
        json_save(REPORT/'latest_checkpoint.json', record)
    if stop:
        agent.max_epochs = epoch
    json_save(REPORT/'training_status.json', dict(status='complete' if stop or (agent.max_epochs != -1 and epoch >= agent.max_epochs) else 'running',
              pid=os.getpid(), epoch=epoch, frame=agent.frame, run=os.environ.get('GYM_SMOKE_RUN'),
              elapsed_training_seconds=elapsed, budget_seconds=4*3600 if LONG else None,
              checkpoint_interval_seconds=1800 if LONG else None,
              checkpoint_interval_epochs=None if LONG else interval,
              last_checkpoint_epoch=agent._linker_last_record.get('epoch'),
              timestamp=time.time(), rnn_done_checks=agent._linker_rnn_done_checks))
    # Convert detached scalar tensors to CPU explicitly; no environment operations.
    def scalar_mean(xs):
        return float(np.mean([float(x.detach().cpu()) if torch.is_tensor(x) else float(x) for x in xs])) if xs else None
    episodes = int(agent.game_rewards.current_size)
    row = dict(epoch=epoch, total_env_steps=agent.frame,
               steps_per_second=TRANSITIONS/ret[3], rollout_time=ret[1],
               actor_update_time=agent._smoke_actor_time, critic_update_time=agent._smoke_critic_time,
               total_epoch_time=ret[3], epoch_wall_with_checkpoint=time.perf_counter()-agent._smoke_epoch_start,
               actor_loss=scalar_mean(ret[4]), critic_loss=agent._smoke_critic_loss,
               actor_value_loss=scalar_mean(ret[5]), entropy=scalar_mean(ret[7]), KL=scalar_mean(ret[8]),
               learning_rate=agent.last_lr, gradient_norm=agent._smoke_actor_grad_norm,
               critic_gradient_norm=agent._smoke_critic_grad_norm, AMP_scale=agent.scaler.get_scale(),
               actor_optimizer_steps=agent._smoke_actor_steps, critic_optimizer_steps=agent._smoke_critic_steps,
               amp_skipped_steps=agent._smoke_amp_skips,
               reward_mean=float(agent.game_rewards.get_mean()[0]) if episodes else None,
               episode_length=float(agent.game_lengths.get_mean()) if episodes else None,
               completed_episode_statistics=episodes,
               episode_statistics_status='available' if episodes else 'no completed episodes available',
               success_rate=None,
               GPU_peak_memory=max(agent._smoke_device_peaks+[memory['device_used']]),
               Torch_peak_allocated=memory['torch_peak_allocated'], Torch_peak_reserved=memory['torch_peak_reserved'],
               non_torch_memory_estimate=memory['device_minus_torch_reserved_unattributed'],
               checkpoint_size=record['size_bytes'], checkpoint_sha256=record['sha256'])
    append_csv(REPORT/'training_metrics.csv',row)
    extras = ret[-1]
    for group in range(6):
        entropy_samples = extras.get('entropies', [])
        entropy_mean = float(np.mean([float(x[group]) for x in entropy_samples])) if len(entropy_samples) else None
        append_csv(REPORT/'sapg_groups.csv',dict(epoch=epoch, group=group, num_envs=BLOCK,
                   exploration_coefficient=float(agent.intr_reward_coef[group*BLOCK]),
                   coefficient_condition=float(agent.intr_reward_coef_embd[group*BLOCK,0]),
                   entropy=entropy_mean, sampled_intrinsic_reward=None,
                   note='Native entropy regularization; mb_intr_rewards absent when intr_reward_model is None'))
    print('COMPLETED_EPOCH', epoch, agent.frame, 'CHECKPOINT', record['sha256'], flush=True)


def install():
    from rl_games.algos_torch.a2c_continuous import A2CAgent
    from rl_games.common.a2c_common import ContinuousA2CBase
    from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
    from isaacgymenvs.tasks.base.vec_task import VecTask
    original_sim = VecTask.create_sim
    def create_sim(self,*args,**kwargs):
        result = original_sim(self,*args,**kwargs)
        snapshot('P2_gpu_physx_created')
        return result
    VecTask.create_sim = create_sim
    original_envs = SimToolReal._create_envs
    def create_envs(self,*args,**kwargs):
        result = original_envs(self,*args,**kwargs)
        snapshot('P3_assets_and_envs_loaded')
        return result
    SimToolReal._create_envs = create_envs
    original_env_init = SimToolReal.__init__
    def env_init(self,*args,**kwargs):
        original_env_init(self,*args,**kwargs)
        snapshot('P4_native_task_initialized')
        assert self.arm_moving_average == self.hand_moving_average == .1
        assert self.viewer is None and not hasattr(self,'camera_handle')
    SimToolReal.__init__ = env_init

    original_init = A2CAgent.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        assert self.num_actors == N_ENVS and self.intr_coef_block_size == BLOCK
        assert self.horizon_length == 16 and (self.max_epochs == -1 or self.max_epochs >= 1)
        expected_batch = 98304 // int(os.environ.get('SIMTOOLREAL_WORLD_SIZE', '1'))
        assert self.minibatch_size == self.central_value_net.minibatch_size == expected_batch
        assert self.is_rnn and self.has_central_value
        assert self.obs_shape == (134,) and self.state_shape == (156,) and self.actions_num == 27
        self._linker_started = time.monotonic()
        self._linker_elapsed_base = 0.
        self._linker_last_saved = 0.
        self._linker_last_record = {}
        self._linker_rnn_done_checks = 0
        self._smoke_completed_epoch = 0
        self._smoke_consecutive_skips = 0
        self._smoke_actor_steps = self._smoke_critic_steps = 0
        self._smoke_actor_grad_norm = self._smoke_critic_grad_norm = None
        def before_step(kind, optimizer, args, kwargs):
            grads = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
            finite_tensors(grads,kind+'_gradients')
            norm = float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in grads])))
            setattr(self,'_smoke_'+kind+'_grad_norm',norm)
        def after_step(kind, optimizer, args, kwargs):
            setattr(self,'_smoke_'+kind+'_steps',getattr(self,'_smoke_'+kind+'_steps')+1)
        for kind,opt in [('actor',self.optimizer),('critic',self.central_value_net.optimizer)]:
            opt.register_step_pre_hook(lambda opt,args,kwargs,kind=kind: before_step(kind,opt,args,kwargs))
            opt.register_step_post_hook(lambda opt,args,kwargs,kind=kind: after_step(kind,opt,args,kwargs))
        cv = self.central_value_net
        original_cv = cv.train_net
        def train_cv():
            mem = snapshot('P9_critic_optimization_before')
            if self.epoch_num == 1 and mem['device_free'] < 4*1024**3:
                raise RuntimeError('First critic optimization free memory below 4 GiB')
            self._smoke_device_peaks.append(mem['device_used'])
            start = time.perf_counter()
            result = original_cv()
            torch.cuda.synchronize()
            self._smoke_critic_time += time.perf_counter()-start
            self._smoke_critic_loss = float(result)
            self._smoke_device_peaks.append(snapshot('P9_critic_optimization_after')['device_used'])
            return result
        cv.train_net = train_cv
        snapshot('P5_actor_critic_created')
        json_save(REPORT/'network_runtime.json',dict(actor_parameters=sum(p.numel() for p in self.model.parameters()),
                  critic_parameters=sum(p.numel() for p in cv.model.parameters()), obs_shape=self.obs_shape,
                  state_shape=self.state_shape, actions_num=self.actions_num,
                  actor_rnn=self.is_rnn, critic_rnn=cv.is_rnn, actor_amp=self.mixed_precision,
                  critic_amp=False, blocks=6, environments_per_block=BLOCK))
    A2CAgent.__init__ = init

    original_augment = ContinuousA2CBase.augment_batch_for_mixed_expl
    def augment(self, batch, extras, repeat_idxs=None):
        result = original_augment(self, batch, extras, repeat_idxs)
        if self.epoch_num == 1:
            assert self.expl_type == 'mixed_expl_learn_param'
            assert self.use_others_experience == 'lf'
            mask = result['off_policy_mask']
            assert mask.any(), 'SAPG must include cross-group experience'
            json_save(REPORT/'sapg_runtime.json',dict(
                algorithm='SAPG',branch='leader_follower_cross_group_augmentation',
                num_envs=self.num_actors,groups=self.num_actors//self.intr_coef_block_size,
                environments_per_group=self.intr_coef_block_size,
                original_rows=len(batch['obses']),augmented_rows=len(result['obses']),
                off_policy_rows=int(mask.sum()),
                group_entropy_coefficients=self.intr_reward_coef[::self.intr_coef_block_size].cpu().tolist()))
        return result
    ContinuousA2CBase.augment_batch_for_mixed_expl = augment

    original_epoch = ContinuousA2CBase.train_epoch
    def train_epoch(self):
        assert self.epoch_num >= 1 and (self.max_epochs == -1 or self.epoch_num <= self.max_epochs)
        self._smoke_epoch_start = time.perf_counter()
        self._smoke_actor_steps = self._smoke_critic_steps = self._smoke_amp_skips = 0
        self._smoke_actor_time = self._smoke_critic_time = 0.
        self._smoke_device_peaks = []
        torch.cuda.reset_peak_memory_stats()
        result = original_epoch(self)
        torch.cuda.synchronize()
        if not isinstance(result,tuple):
            raise RuntimeError('Unexpected restart request in bounded smoke run')
        finite_tensors(self.model.state_dict(),'actor')
        finite_tensors(self.central_value_net.state_dict(),'critic')
        self._smoke_completed_epoch = self.epoch_num
        return result
    ContinuousA2CBase.train_epoch = train_epoch
    original_play = ContinuousA2CBase.play_steps
    original_values = ContinuousA2CBase.get_action_values
    def action_values(self,obs,rnn_states=None):
        if self.zero_rnn_on_done and self.dones is not None and self.dones.any():
            idx=self.dones.nonzero(as_tuple=False).flatten()
            for state in rnn_states:
                assert torch.count_nonzero(state[:,idx,:]) == 0, 'RNN must reset before next decision'
            if self.vec_env.env.control_steps > 0:
                self._linker_rnn_done_checks += int(idx.numel())
        return original_values(self,obs,rnn_states)
    ContinuousA2CBase.get_action_values = action_values
    def play_steps(self):
        self._smoke_device_peaks.append(snapshot('P6_rollout_begin')['device_used'])
        result = original_play(self)
        torch.cuda.synchronize()
        if self.epoch_num == 1:
            # Verify the complete native+supplemental state is serializable before optimization.
            import io
            with io.BytesIO() as stream:
                torch.save({0:self.get_full_state_weights()},stream)
                stream.seek(0)
                trial=torch.load(stream,map_location='cpu')[0]
                assert 'resolved_config_yaml' in trial['linker_full_resume_v1']
                finite_tensors(trial)
                del trial
        self._smoke_device_peaks.append(snapshot('P7_rollout_end')['device_used'])
        return result
    ContinuousA2CBase.play_steps = play_steps
    original_update = A2CAgent.train_actor_critic
    def train_actor_critic(self,batch):
        before = snapshot('P8_actor_optimization_before')
        if self.epoch_num == 1 and before['device_free'] < 4*1024**3:
            raise RuntimeError('First actor optimization free memory below 4 GiB')
        self._smoke_device_peaks.append(before['device_used'])
        old_scale = self.scaler.get_scale()
        old_steps = self._smoke_actor_steps
        start = time.perf_counter()
        result = original_update(self,batch)
        torch.cuda.synchronize()
        self._smoke_actor_time += time.perf_counter()-start
        skipped = self._smoke_actor_steps == old_steps
        self._smoke_amp_skips += int(skipped)
        self._smoke_consecutive_skips = self._smoke_consecutive_skips+1 if skipped else 0
        event=dict(epoch=self.epoch_num, scale_before=old_scale, scale_after=self.scaler.get_scale(),
                               skipped=skipped, consecutive_skips=self._smoke_consecutive_skips,
                               actual_minibatch_rows=len(batch['returns']))
        with (REPORT/'amp_events.jsonl').open('a') as stream:
            stream.write(json.dumps(event)+'\n')
        self._smoke_device_peaks.append(snapshot('P8_actor_optimization_after')['device_used'])
        finite_tensors(result[:4],'actor_losses')
        if self._smoke_consecutive_skips >= 8:
            raise RuntimeError('Eight consecutive AMP optimizer skips')
        return result
    A2CAgent.train_actor_critic = train_actor_critic

    original_get = A2CAgent.get_full_state_weights
    def get_state(self):
        state = original_get(self)
        cv = self.central_value_net
        state['gym_l40_resume'] = dict(critic_optimizer=cv.optimizer.state_dict(),
            critic_epoch=cv.epoch_num,critic_frame=cv.frame,critic_lr=cv.lr,
            critic_scheduler=dict(cv.scheduler.__dict__),actor_scheduler=dict(self.scheduler.__dict__),
            last_lr=self.last_lr,entropy_coef=self.entropy_coef,python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            recovery='approximate; PhysX internal solver/contact state is not serialized')
        from resume_state import capture
        state['linker_full_resume_v1'] = capture(self)
        return state
    A2CAgent.get_full_state_weights = get_state
    original_set = A2CAgent.set_full_state_weights
    def set_state(self,state,set_epoch=True):
        from resume_state import validate_compatibility, restore
        validate_compatibility(self,state)
        original_set(self,state,set_epoch=set_epoch)
        if 'gym_l40_resume' in state:
            restore_extra(self,state)
        restore(self,state['linker_full_resume_v1'])
        self._linker_last_record = dict(epoch=self.epoch_num, frame=self.frame)
    A2CAgent.set_full_state_weights = set_state
    def save(self,fn,override_state=None):
        if not str(fn).startswith(str(CHECKPOINTS)):
            # rl_games can save "best" before finish_epoch runs. Publish the
            # complete checkpoint first, then make the native path an alias.
            canonical = CHECKPOINTS / ('checkpoint_epoch_%08d' % self.epoch_num)
            record = save(self, str(canonical))
            destination = Path(str(fn) + '.pth')
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.%d.tmp' % os.getpid())
            if temporary.is_symlink():
                temporary.unlink()
            temporary.symlink_to(os.path.relpath(record['path'], destination.parent))
            os.replace(temporary, destination)
            return record
        assert self._smoke_completed_epoch == self.epoch_num
        # A native best-model save may already have written this epoch.
        if (self._linker_last_record.get('epoch') == self.epoch_num
                and self._linker_last_record.get('path') == str(fn) + '.pth'):
            return self._linker_last_record
        snapshot('P11_checkpoint_before')
        state = self.get_full_state_weights()
        result = atomic_checkpoint(state,Path(fn+'.pth'),self.epoch_num,self.frame)
        self._linker_last_record = result
        snapshot('P11_checkpoint_after')
        return result
    A2CAgent.save = save


