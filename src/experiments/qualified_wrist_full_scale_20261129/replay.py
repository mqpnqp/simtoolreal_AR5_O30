"""Bounded policy evaluation/video using a training run's frozen D-group CSV."""
import argparse
import hashlib
import json
import os
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', type=Path, help='Optional frozen training run directory')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--checkpoint-manifest', type=Path)
parser.add_argument('--num-envs', type=int, default=24)
parser.add_argument('--steps', type=int, default=600)
parser.add_argument('--seed', type=int, default=951)
parser.add_argument('--video', action='store_true')
parser.add_argument('--viewer', action='store_true')
parser.add_argument('--waypoints', type=Path, help='Inference-only native fixed-goal JSON')
args = parser.parse_args()
assert args.num_envs > 0 and args.steps >= 4
run, out = args.run.resolve() if args.run else None, args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
os.environ.update(SIMTOOLREAL_RUN_DIR=str(out), SIMTOOLREAL_DISTRIBUTED='0',
                  GYM_L40_NATIVE_SMOKE='0', LINKER_NUM_ENVS=str(args.num_envs))

from isaacgym import gymapi
import torch
from omegaconf import OmegaConf
from config import BRANCH, HAND_DRIVE_SHA256, CANDIDATE, ENV, ROOT, ROBOT_CONFIG, HAND_DRIVE_CSV
from native_runtime import install_physical
from rl_games.torch_runner import Runner
from isaacgymenvs.train import launch_rlg_hydra

branch = json.loads(((run or ROBOT_CONFIG)/'branch_definition.json').read_text())
assert branch['branch'] == BRANCH and branch['hand_drive_csv_sha256'] == HAND_DRIVE_SHA256
manifest = json.loads((args.checkpoint_manifest or (run/'latest_checkpoint.json' if run else ROOT/'checkpoints/checkpoint.json')).read_text())
checkpoint = manifest['ranks'][0]['checkpoint']
checkpoint_path = ROOT / checkpoint['path']
assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == checkpoint['sha256']
csv_path = run/'parameter_snapshot/named_gain_table.csv' if run else HAND_DRIVE_CSV
assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == HAND_DRIVE_SHA256
(out/'named_gain_table.csv').write_bytes(csv_path.read_bytes())
cfg = OmegaConf.load(run/'rank0/resolved_config.yaml' if run else ROOT/'configs/train_71950_resolved.yaml')
cfg.task.env.robotProfile = ENV['robotProfile']
cfg.test = True
cfg.checkpoint = str(checkpoint_path)
cfg.multi_gpu = cfg.train.params.config.multi_gpu = False
cfg.train.params.config.num_actors = args.num_envs
cfg.train.params.config.train_dir = str(out/'evaluation_artifacts')
cfg.task.env.numEnvs = args.num_envs
cfg.num_envs = args.num_envs
cfg.seed = args.seed
cfg.graphics_device_id = 0 if args.video else -1
cfg.task.env.linkerNamedHandDriveCsv = str(out/'named_gain_table.csv')
cfg.task.env.useObsDelay = cfg.task.env.useActionDelay = cfg.task.env.useObjectStateDelayNoise = False
cfg.task.env.objectStateXyzNoiseStd = cfg.task.env.objectStateRotationNoiseDegrees = cfg.task.env.jointVelocityObsNoiseStd = 0.
cfg.task.env.forceScale = cfg.task.env.torqueScale = 0.
cfg.task.env.objectScaleNoiseMultiplierRange = [1., 1.]
cfg.task.env.enableCameraSensors = cfg.task.env.capture_video = args.video
cfg.task.env.capture_viewer = args.viewer
cfg.task.env.capture_video_freq = cfg.task.env.capture_viewer_freq = 1
cfg.task.env.capture_video_len = cfg.task.env.capture_viewer_len = args.steps-1
cfg.task.env.capture_viewer_once = True
if args.waypoints:
    cfg.task.env.useFixedGoalStates = True
    cfg.task.env.fixedGoalStatesJsonPath = str(args.waypoints.resolve())
OmegaConf.save(cfg, out/'resolved_config.yaml')
install_physical(evaluation=True)
from ar5_runtime import install as install_wrist
install_wrist(CANDIDATE)


def play(runner, runner_args):
    player = runner.create_player()
    state = torch.load(checkpoint_path, map_location='cpu')
    state = state[0] if 0 in state else state
    player.model.load_state_dict(state['model'], strict=True)
    player.model.eval()
    before = {k:v.detach().clone() for k,v in player.model.state_dict().items()}
    if player.intr_reward_coef_embd is not None:
        player.intr_reward_coef_embd.zero_()  # Trained exploitation group.
    obs = player.env_reset(player.env)
    player.get_batch_size(obs, 1)
    player.reset()
    reward_sum = 0.
    for step in range(args.steps):
        action = player.get_action(obs, is_deterministic=True)
        assert torch.isfinite(action).all()
        obs, reward, done, info = player.env_step(player.env, action)
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        reward_sum += float(reward.mean())
        ids = done.nonzero(as_tuple=False).flatten().to(player.device)
        if player.is_rnn:
            for recurrent in player.states:
                recurrent[:, ids, :] = 0
    assert all(torch.equal(v, player.model.state_dict()[k]) for k,v in before.items())
    result = dict(status='PASS', epoch=int(state['epoch']), inference_steps=args.steps,
                  environments=args.num_envs, optimizer_updates=0, weights_and_normalizers_unchanged=True,
                  hand_drive_csv_sha256=HAND_DRIVE_SHA256, mean_reward_sum=reward_sum,
                  inference_group_coefficient_id=0, old_simulator_state_restored=False,
                  capture_video=args.video, capture_viewer=args.viewer,
                  media_files=[str(p) for p in sorted((out/'videos').glob('*'))],
                  actor_readback=str(out/'actor_drive_readback.json'))
    (out/'inference_result.json').write_text(json.dumps(result,indent=2)+'\n')
    player.env.gym.destroy_sim(player.env.sim)
    print('NATIVE_D_INFERENCE_PASS', json.dumps(result), flush=True)


Runner.run_play = play
os.chdir(out)  # Native video/viewer writers use a relative videos/ directory.
launch_rlg_hydra(cfg)
