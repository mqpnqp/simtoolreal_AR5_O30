"""Preserve upstream task semantics; adapt O30 drives and audit native execution."""
import ast
import hashlib
import inspect
import json
import math
import os
from pathlib import Path

from config import ENV, HAND_DRIVE, HAND_DRIVE_SHA256, HERE, ROBOT_CONFIG, ROOT, flatten

NATIVE = ('_sample_delta_goal','_reset_target','reset_target_pose','_keypoint_reward',
          '_lifting_reward','_distance_delta_rewards','_action_penalties',
          'compute_kuka_reward','_compute_resets','populate_obs_and_states_buffers','pre_physics_step')


def save(name,value):
    p=Path(os.environ['SIMTOOLREAL_RUN_DIR'])/name
    p.write_text(json.dumps(value,indent=2)+'\n')


def install_physical(evaluation=False):
    import linker_contract
    import linker_asset
    from isaacgym import gymapi
    from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
    def validate(cfg):
        for path,expected in flatten(ENV,''):
            if path == 'linkerNamedHandDriveCsv':
                from named_hand_drive import load_named_drive
                assert load_named_drive(cfg['env'][path], HAND_DRIVE_SHA256) == HAND_DRIVE
                continue
            if evaluation and path in ('enableCameraSensors', 'capture_video', 'capture_viewer',
                'useFixedGoalStates', 'fixedGoalStates', 'fixedGoalStatesJsonPath',
                'useObsDelay', 'obsDelayMax', 'useActionDelay', 'actionDelayMax',
                'useObjectStateDelayNoise', 'objectStateDelayMax', 'objectStateXyzNoiseStd',
                'objectStateRotationNoiseDegrees', 'jointVelocityObsNoiseStd',
                'forceScale', 'torqueScale', 'objectScaleNoiseMultiplierRange'):
                continue
            parts=path.split('.');actual=cfg['env']
            for part in parts:actual=actual[part]
            assert actual==expected,(path,actual,expected)
        assert cfg['task']['randomize'] is False  # Dedicated noise mechanisms above remain ON.
        assert math.isclose(cfg['sim']['dt'],1/60) and cfg['sim']['substeps']==2
        assert cfg['env']['controlFrequencyInv']==1
        assert 'graspReward' not in cfg['env'] and 'taskBridge' not in cfg['env']
    linker_contract.validate_fast_config=validate
    original=linker_asset.configure_asset
    def configure(env,asset,properties):
        # The shared adapter applies the named CSV after its legacy defaults.
        original(env,asset,properties)
        assert set(HAND_DRIVE) == {n for n in env.linker_joint_names if n.startswith('o30_')}
        for i,name in enumerate(env.linker_joint_names):
            if name in HAND_DRIVE:
                for key,value in HAND_DRIVE[name].items():
                    assert math.isclose(float(properties[key][i]),value,rel_tol=1e-6,abs_tol=1e-9),(name,key)
        assert all(properties['driveMode']==gymapi.DOF_MODE_POS)
    linker_asset.configure_asset=configure
    original_assets=SimToolReal._handle_head_primitives
    def assets(self,directory):
        result=original_assets(self,directory)
        dest=Path(os.environ['SIMTOOLREAL_RUN_DIR'])/'procedural_assets';dest.mkdir(exist_ok=True)
        rows=[]
        for i,filename in enumerate(result[0]):
            p=Path(filename);data=p.read_bytes();(dest/p.name).write_bytes(data)
            rows.append(dict(index=i,name=p.name,sha256=hashlib.sha256(data).hexdigest()))
        save('procedural_asset_manifest.json',rows)
        return result
    SimToolReal._handle_head_primitives=assets
    from reset_geometry import install as install_reset_validity
    install_reset_validity()


def install(original_distributed_install):
    install_physical()
    original_distributed_install()
    from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
    import textwrap
    reference=json.loads((ROBOT_CONFIG/'upstream_native_hashes.json').read_text())
    checks={n:hashlib.sha256(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(getattr(SimToolReal,n)))).body[0],
                include_attributes=False).encode()).hexdigest()==reference[n] for n in NATIVE}
    assert all(checks.values()),checks
    save('native_method_audit.json',checks)
    import resume_state
    old_fingerprint=resume_state.fingerprint
    contract=hashlib.sha256(b''.join(((ROBOT_CONFIG if p.endswith('.json') else HERE)/p).read_bytes() for p in
        ('config.py','native_runtime.py','reset_geometry.py','reset_geometry.json','candidate.json','wrist_control.py','ar5_runtime.py')) + HAND_DRIVE_SHA256.encode()).hexdigest()
    resume_state.fingerprint=lambda a:dict(old_fingerprint(a),native_goal_contract=contract)
    from rl_games.algos_torch.a2c_continuous import A2CAgent
    original_init=A2CAgent.__init__
    def initialize(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        assert 'hand_bounds_loss_coef' not in self.config
        assert not any(k.startswith(('tc_','rc_','tr_')) for k in vars(self.vec_env.env))
        assert not self.optimizer.state and not self.central_value_net.optimizer.state
        normalizers = {}
        import torch
        for label,model in (('actor',self.model),('critic',self.central_value_net.model)):
            for name,module in model.named_modules():
                if hasattr(module,'running_mean') and hasattr(module,'running_var') and hasattr(module,'count'):
                    assert torch.count_nonzero(module.running_mean).item()==0
                    assert torch.all(module.running_var==1) and torch.all(module.count==1)
                    normalizers[label+'.'+name]=dict(mean_zero=True,var_one=True,count=float(module.count))
        assert normalizers
        save('fresh_initialization.json',dict(epoch=int(self.epoch_num),
            optimizer_state_entries=0,critic_optimizer_state_entries=0,
            old_checkpoint=None,source='new random networks and new normalizers',
            requested_restore=os.environ.get('NATIVE_GOAL_RESUME',''),contract=contract,
            normalizers=normalizers,hand_drive_csv_sha256=HAND_DRIVE_SHA256))
    A2CAgent.__init__=initialize
    import smoke_runtime
    old_finish=smoke_runtime.finish_epoch
    def finish(agent,result):
        old_finish(agent,result)
        if agent.epoch_num%25==0 or agent.epoch_num<=3:
            env=agent.vec_env.env
            save('native_progress.json',dict(epoch=agent.epoch_num,
                current_mean_goals=float(env.successes.float().mean()),
                completed_episode_mean_goals=float(env.prev_episode_successes.float().mean()),
                tolerance=float(env.success_tolerance),
                mean_keypoint_error=float(env.keypoints_max_dist_fixed_size.mean()),
                ever_lifted_fraction=float(env.lifted_object.float().mean()),
                goal_xyz_min=env.goal_states[:,:3].min(0).values.tolist(),
                goal_xyz_max=env.goal_states[:,:3].max(0).values.tolist(),
                object_noise_scale_min=float(env.object_scale_noise_multiplier.min()),
                object_noise_scale_max=float(env.object_scale_noise_multiplier.max()),
                reset_reasons=getattr(env,'cumulative_reset_reason_counts',{})))
    smoke_runtime.finish_epoch=finish
