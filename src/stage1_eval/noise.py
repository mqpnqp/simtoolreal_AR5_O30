"""Paired post-construction noise in the actor's physical sensor channels."""
import math

import torch


LEVELS = {
    "L0": (0., 0., 0., 0.),
    "L1": (.003, 2., .005, .05),
    "L2": (.008, 5., .015, .15),
    "L2-ObjOnly": (.008, 5., 0., 0.),
    "L3": (.015, 10., .030, .30),
}


def quat_mul(left, right):
    lv, lw = left[..., :3], left[..., 3:4]
    rv, rw = right[..., :3], right[..., 3:4]
    return torch.cat((lw * rv + rw * lv + torch.linalg.cross(lv, rv),
                      lw * rw - (lv * rv).sum(dim=-1, keepdim=True)), dim=-1)


def quat_rotate(quat, vector):
    qv = quat[..., :3]
    cross = 2 * torch.linalg.cross(qv, vector)
    return vector + quat[..., 3:4] * cross + torch.linalg.cross(qv, cross)


def quat_conjugate(quat):
    return torch.cat((-quat[..., :3], quat[..., 3:4]), dim=-1)


def quat_from_rotvec(rotvec):
    angle = rotvec.norm(dim=-1, keepdim=True)
    return torch.cat((rotvec * (.5 * torch.sinc(angle / (2 * math.pi))), torch.cos(.5 * angle)), dim=-1)


class ActorNoise:
    def __init__(self, env, level, seed):
        self.env = env
        self.sigmas = LEVELS[level]
        self.rng = torch.Generator(device=env.device).manual_seed(seed)
        self.fields = {}
        offset = 0
        for name in env.obs_list:
            width = env.obs_type_size_dict[name]
            self.fields[name] = slice(offset, offset + width)
            offset += width
        assert offset == 134
        self.num_joints = self.fields["joint_pos"].stop - self.fields["joint_pos"].start
        d = self.num_joints
        self.pos_scale = 2. / (env.arm_hand_dof_upper_limits[:d] - env.arm_hand_dof_lower_limits[:d])

    def __call__(self, clean):
        sigma_xyz, sigma_deg, sigma_q, sigma_qd = self.sigmas
        if not any(self.sigmas):
            return clean
        d = self.num_joints
        draws = torch.randn((self.env.num_envs, 6 + 2*d), dtype=clean.dtype,
                            device=clean.device, generator=self.rng)
        obs = clean.clone()
        if sigma_xyz or sigma_deg:
            delta_pos = sigma_xyz * draws[:, :3]
            delta_rot = quat_from_rotvec(math.radians(sigma_deg) * draws[:, 3:6])
            rotation = self.fields["object_rot"]
            obs[:, rotation] = quat_mul(delta_rot, clean[:, rotation])
            centered = self.env.obj_keypoint_pos - self.env.object_pos[:, None, :]
            shift = quat_rotate(delta_rot[:, None, :], centered) - centered + delta_pos[:, None, :]
            for key in ("keypoints_rel_palm", "keypoints_rel_goal"):
                obs[:, self.fields[key]] += shift.reshape(len(clean), -1)
        if sigma_q:
            obs[:, self.fields["joint_pos"]] += draws[:, 6:6+d] * sigma_q * self.pos_scale
        if sigma_qd:
            obs[:, self.fields["joint_vel"]] += draws[:, 6+d:] * sigma_qd
        return obs
