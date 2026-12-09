"""O30 reset validity: preserve native sampling, reject table penetration only."""
import json
from config import ROBOT_CONFIG


class ResetGeometry:
    def __init__(self,device):
        import torch
        self.torch=torch
        data=json.loads((ROBOT_CONFIG/'reset_geometry.json').read_text())
        tensor=lambda a:torch.tensor(a,dtype=torch.float32,device=device)
        self.base=tensor(data['base']);self.root=data['base_name'];self.table=data['table_z']
        self.joints=[(j['parent'],j['child'],tensor(j['origin']),tensor(j['axis']),j['index']) for j in data['joints']]
        self.boxes={n:tensor(v) for n,v in data['boxes'].items()}
    def clearance(self,q):
        t=self.torch;n=len(q)
        r={self.root:self.base[:3,:3].expand(n,3,3)};p={self.root:self.base[:3,3].expand(n,3)}
        low=t.full((n,),float('inf'),device=q.device)
        eye=t.eye(3,device=q.device)
        for pa,ch,o,axis,i in self.joints:
            rr=r[pa]@o[:3,:3];pp=p[pa]+(r[pa]@o[:3,3]).squeeze(-1)
            if i is not None:
                x,y,z=axis.unbind();zero=t.zeros_like(x)
                skew=t.stack([zero,-z,y,z,zero,-x,-y,x,zero]).reshape(3,3)
                angle=q[:,i,None,None];rot=eye+angle.sin()*skew+(1-angle.cos())*(skew@skew)
                rr=rr@rot
            r[ch],p[ch]=rr,pp
            if ch in self.boxes:
                zz=rr[:,2,:]@self.boxes[ch].T+pp[:,2:3]
                low=t.minimum(low,zz.min(1).values-self.table)
        return low


def install():
    import torch
    from isaacgym import gymtorch
    from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
    original=SimToolReal.reset_idx
    def reset(self,env_ids,reset_buf_idxs=None,episode_reset=True,tensor_reset=True):
        original(self,env_ids,reset_buf_idxs,episode_reset,tensor_reset)
        if not len(env_ids) or reset_buf_idxs is not None or not tensor_reset:return
        if not hasattr(self,'_native_reset_geometry'):
            self._native_reset_geometry=ResetGeometry(self.device)
        remaining=env_ids
        for attempt in range(32):
            clear=self._native_reset_geometry.clearance(self.arm_hand_dof_pos[remaining])
            remaining=remaining[clear<.005]
            if not remaining.numel():break
            default=self.hand_arm_default_dof_pos
            lower,upper=self.arm_hand_dof_lower_limits,self.arm_hand_dof_upper_limits
            noise=torch.rand((len(remaining),self.num_hand_arm_dofs),device=self.device)
            self.arm_hand_dof_pos[remaining]=default+.1*(lower-default+(upper-lower)*noise)
        else:raise RuntimeError('Unable to sample collision-free hand/table initialization')
        # Preserve the native velocities. This is an initialization-only validity
        # check; no target/reward or in-episode motion restriction is introduced.
        self.prev_targets[env_ids,:self.num_hand_arm_dofs]=self.arm_hand_dof_pos[env_ids]
        self.cur_targets[env_ids,:self.num_hand_arm_dofs]=self.arm_hand_dof_pos[env_ids]
        indices=self.robot_indices[env_ids].to(torch.int32)
        self.deferred_set_dof_state_tensor_indexed([indices])
        self.gym.set_dof_position_target_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.prev_targets),gymtorch.unwrap_tensor(indices),len(indices))
    SimToolReal.reset_idx=reset
