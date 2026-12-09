import os
"""Supplement native state at completed-epoch boundaries; no PhysX cache claim."""
import hashlib
import json
import time
from pathlib import Path
import torch
from isaacgym import gymtorch

EXTRA_ENV = ('obs_buf','states_buf','rew_buf','timeout_buf','randomize_buf',
             'control_steps','actions','action_queue','obs_queue','object_state_queue',
             'object_scale_noise_multiplier','_tyler_curriculum_scale',
             'fingertip_pos_rel_object','fingertip_pos_rel_object_prev',
             'total_successes','total_resets','successes_count',
             'table_sensor_forces_raw','table_sensor_forces_smoothed','max_table_sensor_force_norm_smoothed',
             'grasp_reward_state','grasp_episode_metrics','grasp_completed_totals')


def fingerprint(agent):
    env=agent.vec_env.env
    profile=Path(env.cfg['env']['robotProfile']).read_bytes()
    return dict(num_envs=env.num_envs, actions=env.num_actions, obs=env.num_observations,
                states=env.num_states, joint_names=env.linker_joint_names,
                profile_sha256=hashlib.sha256(profile).hexdigest(),
                environment_config_sha256=hashlib.sha256(json.dumps(env.cfg,sort_keys=True,default=str).encode()).hexdigest(),
                horizon=agent.horizon_length, block=agent.intr_coef_block_size)


def capture(agent):
    env=agent.vec_env.env
    assert not env.set_dof_state_object_indices and not env.set_actor_root_state_object_indices
    return dict(fingerprint=fingerprint(agent),
        env={name:getattr(env,name) for name in EXTRA_ENV if hasattr(env,name)},
        curriculum_elapsed=time.time()-env._last_tyler_curriculum_update,
        amp_consecutive_skips=agent._smoke_consecutive_skips,
        learning_wall_seconds=agent._linker_elapsed_base+time.monotonic()-agent._linker_started,
        rnn_done_checks=agent._linker_rnn_done_checks,
        sapg_coefficients=agent.intr_reward_coef,
        sapg_embeddings=agent.intr_reward_coef_embd,
        resolved_config_yaml=(Path(os.environ['SIMTOOLREAL_RUN_DIR']) / 'resolved_config.yaml').read_text(),
        recovery='Complete explicit learning/task state; PhysX internal caches unavailable')


def validate_compatibility(agent,state):
    extra=state['linker_full_resume_v1']
    assert extra['fingerprint']==fingerprint(agent), 'Refusing incompatible robot/dimensions/grouping'
    assert state['current_rewards'].shape[0]==agent.num_actors


def restore(agent,extra):
    env=agent.vec_env.env
    for name,value in extra['env'].items():
        current=getattr(env,name,None)
        if torch.is_tensor(value):
            value=value.to(env.device)
            if torch.is_tensor(current):
                assert current.shape==value.shape,name
                current.copy_(value)
            else:
                setattr(env,name,value.clone())
        else:
            setattr(env,name,value)
    env._last_tyler_curriculum_update=time.time()-extra['curriculum_elapsed']
    agent._smoke_consecutive_skips=extra['amp_consecutive_skips']
    agent._linker_rnn_done_checks=extra['rnn_done_checks']
    agent._linker_elapsed_base=extra['learning_wall_seconds']
    agent._linker_last_saved=agent._linker_elapsed_base
    agent._linker_started=time.monotonic()
    assert torch.equal(agent.intr_reward_coef,extra['sapg_coefficients'].to(agent.ppo_device))
    assert torch.equal(agent.intr_reward_coef_embd,extra['sapg_embeddings'].to(agent.ppo_device))
    # Apply restored position/velocity and controller targets before any physics tick.
    env.set_dof_state_tensor_indexed()
    env.gym.set_dof_position_target_tensor(env.sim,gymtorch.unwrap_tensor(env.cur_targets))
    torch.cuda.synchronize()
