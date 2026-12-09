import sys
import numpy as np
import torch
from isaacgym import gymtorch
def inject(e,ids,cases):
    assert not getattr(e,'stress_started',False)
    if not hasattr(e,'initnoise_commands'):
        lower=e.arm_hand_dof_lower_limits[:27].cpu().numpy()
        upper=e.arm_hand_dof_upper_limits[:27].cpu().numpy()
        nominal=e.hand_arm_default_dof_pos[:27].cpu().numpy()
        q=[];v=[]
        for row in cases:
            rng=np.random.default_rng(np.random.SeedSequence([row['seed'],0]))
            q.append(rng.uniform(np.maximum(lower,nominal-.01),np.minimum(upper,nominal+.01)))
            v.append(rng.uniform(-.01,.01,27))
        e.initnoise_commands=tuple(torch.as_tensor(np.array(x),dtype=torch.float32,device=e.device) for x in (q,v))
        e.initnoise_seeds=[r['seed'] for r in cases]
    q,v=e.initnoise_commands
    e.arm_hand_dof_pos[ids]=q[ids];e.arm_hand_dof_vel[ids]=v[ids]
    e.prev_targets[ids,:27]=q[ids];e.cur_targets[ids,:27]=q[ids]
    actors=e.robot_indices[ids].to(torch.int32)
    e.gym.set_dof_position_target_tensor_indexed(e.sim,gymtorch.unwrap_tensor(e.prev_targets),gymtorch.unwrap_tensor(actors),len(ids))
    e.deferred_set_dof_state_tensor_indexed([actors])
def independent_sensor_noise(cases):
    # Only the native joint_vel observation draw is replaced; same N(0,1), scaled by env.py.
    original=torch.randn_like
    gens=[np.random.default_rng(np.random.SeedSequence([r['seed'],1])) for r in cases]
    cache=[]
    def draw(x,*a,**kw):
        f=sys._getframe(1)
        if f.f_code.co_filename.endswith('/simtoolreal/env.py') and f.f_locals.get('obs_dict',{}).get('joint_vel') is x:
            if not cache:
                z=np.stack([g.standard_normal((64,x.shape[1])).astype('float32') for g in gens],axis=1)
                cache.extend(reversed(torch.as_tensor(z,device=x.device,dtype=x.dtype).unbind(0)))
            return cache.pop()
        return original(x,*a,**kw)
    torch.randn_like=draw
