
"""Opt-in native SimToolReal integration for the AR5 wrist candidate."""
from functools import wraps
from wrist_control import project_wrist
import torch

def install(candidate):
    from isaacgym import gymtorch
    from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
    import named_hand_drive

    configure=named_hand_drive.configure_named_drive
    @wraps(configure)
    def arm_drive(env,properties,names):
        assert abs(float(properties['lower'][6])+torch.pi/2)<1e-6
        assert abs(float(properties['upper'][6])-torch.pi/2)<1e-6
        properties['stiffness'][4:7]=candidate['wrist_kp']
        properties['damping'][4:7]=candidate['wrist_kd']
        configure(env,properties,names)
    named_hand_drive.configure_named_drive=arm_drive


    # Native pre_physics_step submits DOF state immediately before it submits
    # position targets, so project once at that handoff, before Gym consumes them.
    submit_states=SimToolReal.set_dof_state_tensor_indexed
    @wraps(submit_states)
    def set_dof_state_tensor_indexed(self):
        self.cur_targets[:,5:7]=project_wrist(self.cur_targets[:,5:7])
        self.prev_targets[:,5:7]=self.cur_targets[:,5:7]
        if self.VISUALIZE_PD_TARGET_AS_BLUE_ROBOT:
            start=self.num_hand_arm_dofs + 5
            self.cur_targets[:,start:start+2]=self.cur_targets[:,5:7]
            self.blue_robot_arm_hand_dof_pos[:,5:7]=self.cur_targets[:,5:7]
        return submit_states(self)
    SimToolReal.set_dof_state_tensor_indexed=set_dof_state_tensor_indexed

    base_reset=SimToolReal.reset_idx
    @wraps(base_reset)
    def reset_idx(self,env_ids,reset_buf_idxs=None,episode_reset=True,tensor_reset=True):
        base_reset(self,env_ids,reset_buf_idxs,episode_reset,tensor_reset)
        if not tensor_reset or not len(env_ids):
            return
        wrist=self.arm_hand_dof_pos[env_ids,5:7]
        limited=project_wrist(wrist)
        changed=((limited-wrist).abs()>1e-6).any(dim=-1,keepdim=True)
        if not changed.any():
            return
        self.arm_hand_dof_pos[env_ids,5:7]=limited
        self.arm_hand_dof_vel[env_ids,5:7]=torch.where(changed,0.,self.arm_hand_dof_vel[env_ids,5:7])
        self.prev_targets[env_ids,5:7]=limited
        self.cur_targets[env_ids,5:7]=limited
        if self.VISUALIZE_PD_TARGET_AS_BLUE_ROBOT:
            self.blue_robot_arm_hand_dof_pos[env_ids,5:7]=limited
        indices=self.robot_indices[env_ids].to(torch.int32)
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,gymtorch.unwrap_tensor(self.prev_targets),gymtorch.unwrap_tensor(indices),len(indices))
    SimToolReal.reset_idx=reset_idx


