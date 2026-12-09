"""Drive the immutable release through a single isolated stress-test batch."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time

from isaacgym import gymapi, gymtorch
import numpy as np
import torch
from omegaconf import OmegaConf
from rl_games.torch_runner import Runner
from isaacgymenvs.train import launch_rlg_hydra
from isaacgymenvs.tasks.simtoolreal.env import SimToolReal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "src/experiments/qualified_wrist_full_scale_20261129"
sys.path[:0] = [str(BASE), str(ROOT / "configs")]
from config import BRANCH, CANDIDATE, ENV, HAND_DRIVE_SHA256
import linker_contract
from native_runtime import install_physical
from ar5_runtime import install as install_wrist
from cases import CUSTOM_GROUPS, make_cases, sha
from noise import ActorNoise, LEVELS, quat_from_rotvec, quat_mul, quat_rotate
from protocol import THRESHOLD_M, strict_arrival, native_scalar_tolerance
from rollout import roll_out
from gate_e import Gate
from native_gate import verify_native_creation, AGGREGATE_FLAGS


CHECKPOINT_HASH = "726e883c24fb3a2baeed72fd2207dede2b7d22260d96b4fd908e7a5eaf2b0609"
COMMIT = "493aafdb930d8240625f3157d1fc18ed22cb105d9cf7ae6b8b5a0345f9dd76bf"
SEED = 20261207
NOISE_SEED = SEED + 100_000
TCP_LINK = "AR5_5_08R_W4C4A6_tcp"


def dump(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def install_hooks(cases, goals, assets, group, env_cfg, overrides, lift_config, order):
    counts_np = np.asarray([len(goal) for goal in goals])
    padded = np.stack([np.vstack((g, np.repeat(g[-1:], counts_np.max() - len(g), axis=0))) for g in goals])
    initial = np.asarray([row["initial_pose"] for row in cases])
    shifts = np.asarray([row["table_shift_m"] for row in cases])
    rotation_radians = np.deg2rad(lift_config["angles_deg"])

    install_physical(evaluation=True)
    install_wrist(CANDIDATE)
    verify_native_creation(SimToolReal, gymapi.Gym)
    validate_physical = linker_contract.validate_fast_config

    def validate_eval(cfg):
        restored = copy.deepcopy(cfg)
        for key, val in overrides.items():
            assert cfg["env"][key] == val, key
            if key in ENV:
                restored["env"][key] = ENV[key]
        validate_physical(restored)

    linker_contract.validate_fast_config = validate_eval

    def benchmark_assets(self, directory):
        del directory
        ordered = order
        self.max_consecutive_successes = int(counts_np.max()) + 1
        return [str(obj.path) for obj in ordered], [obj.scale for obj in ordered], [False] * len(ordered)

    SimToolReal._handle_head_primitives = benchmark_assets

    original_reset_obj = SimToolReal.reset_object_pose

    def reset_object(self, ids, reset_buf_idxs=None, tensor_reset=True):
        assert not getattr(self, "stress_started", False), "in-episode reset"
        original_reset_obj(self, ids, reset_buf_idxs, tensor_reset)
        if len(ids) and reset_buf_idxs is None and tensor_reset:
            starts = torch.as_tensor(initial, dtype=torch.float32, device=self.device)
            shift_z = torch.as_tensor(shifts, dtype=torch.float32, device=self.device)
            self.object_init_state[ids, :7] = starts[ids]
            self.root_state_tensor[self.object_indices[ids], :7] = starts[ids]
            self.root_state_tensor[self.object_indices[ids], 7:13] = 0.
            self.table_init_state[ids, 2] += shift_z[ids]
            self.root_state_tensor[self.table_indices[ids], 2] = self.table_init_state[ids, 2]

    SimToolReal.reset_object_pose = reset_object

    def reset_target(self, ids, reset_buf_idxs=None, tensor_reset=True, is_first_goal=True):
        del is_first_goal
        assert reset_buf_idxs is None and tensor_reset
        if not len(ids):
            return
        if not hasattr(self, "stress_goals"):
            self.stress_goals = torch.as_tensor(padded, dtype=torch.float32, device=self.device)
            self.stress_counts = torch.as_tensor(counts_np, device=self.device)
            self.stress_angles = torch.as_tensor(rotation_radians, dtype=torch.float32, device=self.device)
            self.stress_anchor_mask = torch.zeros(len(cases), dtype=torch.bool, device=self.device)
        index = torch.minimum(self.successes[ids].long(), self.stress_counts[ids] - 1)
        if group == "reorient" and getattr(self, "stress_started", False):
            anchor = ids[(index == 1) & ~self.stress_anchor_mask[ids]]
            if len(anchor):
                local_axis = self.palm_center_offset[anchor]
                local_axis = local_axis / local_axis.norm(dim=-1, keepdim=True)
                world_axis = quat_rotate(self._palm_rot[anchor], local_axis)
                rotations = quat_from_rotvec(world_axis[:, None, :] * self.stress_angles[None, :, None])
                self.stress_goals[anchor, 1:, :3] = self.object_state[anchor, None, :3]
                self.stress_goals[anchor, 1:, 3:7] = quat_mul(rotations, self.object_state[anchor, None, 3:7])
                self.stress_anchor_mask[anchor] = True
        pose = self.stress_goals[ids, index]
        self.goal_states[ids, :7] = pose
        self.root_state_tensor[self.goal_object_indices[ids], :7] = pose
        self.root_state_tensor[self.goal_object_indices[ids], 7:13] = 0.
        self.deferred_set_actor_root_state_tensor_indexed([self.goal_object_indices[ids]])

    SimToolReal._reset_target = reset_target

    original_reset_idx = SimToolReal.reset_idx

    def read_reset(self, ids, reset_buf_idxs=None, episode_reset=True, tensor_reset=True):
        original_reset_idx(self, ids, reset_buf_idxs, episode_reset, tensor_reset)
        if len(ids) and tensor_reset and reset_buf_idxs is None:
            from initnoise import inject
            inject(self,ids,cases)
            self.stress_initial = torch.cat((self.arm_hand_dof_pos, self.arm_hand_dof_vel,
                                             self.object_init_state[:, :13], self.table_init_state[:, :13]), dim=-1).clone()

    SimToolReal.reset_idx = read_reset

    if group == "impulse":
        original_step = SimToolReal.pre_physics_step

        def step_and_disturb(self, *args, **kwargs):
            original_step(self, *args, **kwargs)
            rows = self.stress_pulse_mask
            if rows.any():
                force = torch.zeros_like(self.rb_forces)
                force[:, self.object_rb_handles[0], :] = self.stress_force * rows[:, None]
                applied = self.gym.apply_rigid_body_force_tensors(self.sim, gymtorch.unwrap_tensor(force),
                                                                None, gymapi.ENV_SPACE)
                assert applied, "PhysX rejected the one-control-step impulse"

        SimToolReal.pre_physics_step = step_and_disturb


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("L0", "reorient"), default="L0")
    parser.add_argument("--cases", type=Path, help="Ordered JSON case manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"checkpoints/ar5_o30_epoch_071950_rank0.pth")
    parser.add_argument("--smoke-steps", type=int, choices=(12,))
    args = parser.parse_args()
    if args.cases is None and args.smoke_steps is None:
        parser.error("--cases is required for a scored run")
    ckpt=args.checkpoint.resolve(strict=True)
    if sha(ckpt)!=CHECKPOINT_HASH:
        raise ValueError("Expected the verified epoch 71,950 rank 0 weight")
    config = OmegaConf.load(ROOT/"configs/selection_formal_0_30_resolved.yaml")
    seed=SEED
    reorient=json.loads((ROOT/"configs/reorientation_90deg.json").read_text())
    cases,goals,assets=make_cases(args.group,seed,ROOT,args.cases,reorient)
    receipt=dict(epoch=71950, frame=28291891200, sha256=CHECKPOINT_HASH, path=str(ckpt))
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"checkpoint_lock.json",receipt)
    os.environ.update(SIMTOOLREAL_RUN_DIR=str(out), SIMTOOLREAL_DISTRIBUTED="0", GYM_L40_NATIVE_SMOKE="0")
    os.chdir(out)
    config.num_envs = config.task.env.numEnvs = config.train.params.config.num_actors = len(cases)
    config.checkpoint = config.train.params.load_path = str(ckpt)
    config.seed = seed
    config.task.env.robotProfile=ENV["robotProfile"]
    config.task.env.linkerNamedHandDriveCsv=ENV["linkerNamedHandDriveCsv"]
    env_cfg=config.task.env
    policy_meta=OmegaConf.to_container(config.isolated_evaluation)
    assert policy_meta['physx_aggregate'] == AGGREGATE_FLAGS
    assert policy_meta['sapg_condition'] == 0.
    named=policy_meta['named_arm_dof']
    arm4={n:named[n] for n in named if n.endswith(('_1','_2','_3','_4'))}
    drive_path = out / "resolved_drive.json"
    if not drive_path.exists():
        dump(drive_path, arm4)
    else:
        assert json.loads(drive_path.read_text()) == arm4
    # Apply E arm properties at asset creation, before the named hand-drive verifier.
    import named_hand_drive
    original=named_hand_drive.configure_named_drive
    def configure(env,props,names):
        for n,p in arm4.items():
            j=names.index(n);props['stiffness'][j]=p['stiffness'];props['damping'][j]=p['damping']
        return original(env,props,names)
    named_hand_drive.configure_named_drive=configure
    assert 0 < len(cases) <= 120 and args.group in ('L0','reorient')
    overrides={k:env_cfg[k] for k in ENV if k in env_cfg and k not in ('asset','linkerNamedHandDriveCsv') and env_cfg[k]!=ENV[k]}
    del config.isolated_evaluation
    config.train.params.config.train_dir=str(out/'inference_artifacts')
    gate = Gate(out, len(cases))
    dump(out / "cases.json", cases)
    dump(out / "protocol.json", dict(commit=COMMIT, checkpoint=receipt, branch="epoch71950_stage1",
                                    threshold_m=THRESHOLD_M, comparison="<=", strict_arrival_frames=1, physx_actor_aggregation=True,
                                    opposition_contact_required=False,
                                    group=args.group, suite="stage1", seed=seed, noise_seed=seed + 100_000,
                                    sensor_sigmas=LEVELS.get(args.group, LEVELS["L0"]), sim_hz=60,
                                    sim_substeps=2, native_per_waypoint_idle_limit_steps=600,
                                    relative_axis="released hand-base origin to palm-center vector",
                                    custom_goals=[g.tolist() for g in goals] if args.group in CUSTOM_GROUPS else None))
    OmegaConf.save(config, out / "resolved_config.yaml")
    order=list(assets.values())
    if not all(assets[row["object"]] is order[i % len(order)] for i,row in enumerate(cases)):
        order=[assets[row["object"]] for row in cases]
    install_hooks(cases, goals, assets, args.group, env_cfg, overrides, reorient, order)

    def play(runner, runner_args):
        del runner_args
        player = runner.create_player()
        state = torch.load(ckpt, map_location="cpu")
        state = state[0] if 0 in state else state
        assert int(state["epoch"]) == receipt["epoch"] and int(state["frame"]) == receipt["frame"]
        player.model.load_state_dict(state["model"], strict=True)
        player.model.eval()
        if player.intr_reward_coef_embd is not None:
            player.intr_reward_coef_embd.fill_(policy_meta["sapg_condition"])
        gate.check("SAPG_coefficient",player.intr_reward_coef_embd.unique().tolist(),[0.])
        versions = {key: val._version for key, val in player.model.state_dict().items()}
        env = player.env
        gate.check("native_aggregation", env.native_aggregate_readback,
                   {"begin_calls": len(cases), "end_calls": len(cases), "self_collision": True, "gym_proxy": False})
        assert env.device == "cuda:0" and env.num_envs == len(cases) and env.num_actions == 27
        assert list(map(str, env.object_asset_files)) == [str(asset.path) for asset in order]
        assert env.force_scale == env.torque_scale == env.lin_vel_impulse_scale == env.ang_vel_impulse_scale == 0.
        assert torch.all(env.reset_buf)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        noise = ActorNoise(env, args.group if args.group in LEVELS else "L0", seed + 100_000)
        from initnoise import independent_sensor_noise
        independent_sensor_noise(cases)
        gate.base(env)
        wrist = []
        for instance, actor in zip(env.envs, env.robots):
            props = env.gym.get_actor_dof_properties(instance, actor)
            wrist.append([[float(props["stiffness"][j]),float(props["damping"][j])] for j in range(4,7)])
        gate.check("PhysX_J5_to_J7_Kp_Kd", wrist, [[[175.,10.]]*3 for _ in cases])
        gate.check("parked_left_table_asset", env.cfg["env"]["asset"]["table"], "pad99r4/bench_parked_left.urdf")
        table_dofs = [env.gym.get_actor_dof_count(e, a) for e,a in zip(env.envs,env.tables)] if hasattr(env, "tables") else [
            env.gym.get_actor_dof_count(e, env.gym.find_actor_handle(e, "table_object")) for e in env.envs]
        gate.check("parked_left_table_dof_counts", sorted(set(table_dofs)), [0])
        qnames = env.gym.get_actor_dof_names(env.envs[0], env.robots[0])
        dump(out / "capture_manifest.json", dict(joint_names=qnames, robot=str(ROOT/"assets"/env_cfg.asset.robot),
             table=str(ROOT/"assets"/env_cfg.asset.table), assets={n:str(a.path) for n,a in assets.items()},
             control_hz=60, parked_left_actor="fixed links inside table URDF, zero DOF; no action input"))
        old_pre=env.pre_physics_step
        def pre(*args,**kwargs):
            result=old_pre(*args,**kwargs)
            if 'frame0_max_abs_q_minus_nominal_rad' not in gate.data['checks']:
                gate.frame0(env)
            return result
        env.pre_physics_step=pre
        env.parity_gate=gate
        stats = roll_out(player, noise, cases, out, args.group, args.smoke_steps, TCP_LINK)
        assert versions == {key: val._version for key, val in player.model.state_dict().items()}
        dump(out / "runtime.json", dict(stats, wall_seconds=time.monotonic() - started,
                                        strict_truth_gate_audited=True, policy_parameters_unchanged=True))
        env.gym.destroy_sim(env.sim)

    Runner.run_play = play
    launch_rlg_hydra(config)


if __name__ == "__main__":
    main()
