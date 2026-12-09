import json,sys,os,inspect
from pathlib import Path
import numpy as np
import torch

class Gate:
 def __init__(self,out,num_envs):
  self.num_envs=num_envs
  self.file=out/'runtime_parity_gate.json';self.out=out
  self.data={'status':'PENDING','checks':{},'phase':out.name,'checkpoint':json.loads((out/'checkpoint_lock.json').read_text())}
  self.save()
 def save(self):
  for p in [self.file]:
   t=p.with_suffix('.new');t.write_text(json.dumps(self.data,indent=2,allow_nan=False));t.replace(p)
 def check(self,k,v,w):
  self.data['checks'][k]={'readback':v,'expected':w,'pass':v==w}
  if v!=w:self.data['status']='FAIL'
  self.save()
  if v!=w:raise RuntimeError('PARITY GATE FAILURE '+k+' '+repr(v)+' != '+repr(w))
 def base(self,e):
  v=e.cfg['env']; self.check('all_actors',len(e.robots),self.num_envs)
  names=e.gym.get_actor_dof_names(e.envs[0],e.robots[0])
  drive=json.loads((self.out/'resolved_drive.json').read_text()); indices=[names.index(n) for n in drive]
  pairs=set()
  for s,a in zip(e.envs,e.robots):
   p=e.gym.get_actor_dof_properties(s,a)
   vs=tuple((float(p['stiffness'][j]),float(p['damping'][j])) for j in indices);pairs.add(vs)
  self.check('PhysX_J1_to_J4_Kp_Kd',[[list(x) for x in row] for row in sorted(pairs)],[[[float(p['stiffness']),float(p['damping'])] for p in drive.values()]])
  for k,w in dict(useObsDelay=False,useActionDelay=False,useObjectStateDelayNoise=False,jointVelocityObsNoiseStd=.01,objectStateXyzNoiseStd=0.,objectStateRotationNoiseDegrees=0.,tableResetZRange=0.,resetWhenDropped=False,forceConsecutiveNearGoalSteps=False,evalSuccessTolerance=.01,useFixedInitObjectPose=True,randomizeObjectRotation=False,resetDofPosRandomIntervalArm=0.,resetDofPosRandomIntervalFingers=0.,resetDofVelRandomInterval=0.,resetPositionNoiseX=0.,resetPositionNoiseY=0.,resetPositionNoiseZ=0.).items():self.check(k,v[k],w)
  self.check('object_scale_range',list(v['objectScaleNoiseMultiplierRange']),[1.,1.])
  self.check('randomize',bool(e.cfg['task']['randomize']),False)
  self.check('active_generic_noise',list(e.dr_randomizations.keys()),[])
  self.check('loaded_paper_or_continuation_modules',[n for n in sys.modules if n.split('.')[-1] in ('paper_runtime','continuation_runtime','curriculum_runtime')],[])
  self.check('has_whole_episode_counter',hasattr(e,'episode_step_buf'),False)
  self.check('force_torque_linear_angular_impulses',[float(e.force_scale),float(e.torque_scale),float(e.lin_vel_impulse_scale),float(e.ang_vel_impulse_scale)],[0.]*4)
  self.check('native_waypoint_horizon_steps',int(e.max_episode_length),600)
  self.check('success_steps',int(e.success_steps),1)
  self.check('keypoint_scale',float(e.keypoint_scale),1.5)
 def frame0(self,e):
  e.gym.refresh_dof_state_tensor(e.sim);e.gym.refresh_actor_root_state_tensor(e.sim)
  names=e.gym.get_actor_dof_names(e.envs[0],e.robots[0]);profile=json.loads((Path(__file__).resolve().parents[2]/'configs/robot_71950/robot_profile.json').read_text())
  nominal=torch.tensor([profile['arm_joint_pos'].get(n,0.) for n in names],device=e.device,dtype=e.arm_hand_dof_pos.dtype)
  q,v=e.arm_hand_dof_pos.clone(),e.arm_hand_dof_vel.clone()
  self.data['frame0_point']='post reset DOF submission and PhysX refresh, before first integration'
  np.savez_compressed(self.out/'physx_frame0.npz',q=q.cpu().numpy(),qd=v.cpu().numpy(),nominal=nominal.cpu().numpy(),joints=names)
  requested=torch.tensor([1.13454,.50802,-.29104,1.56447,-1.35818,-.55851,0.],device=e.device,dtype=q.dtype)
  self.check('arm_nominal_matches_requested_rounding',bool(torch.all((nominal[:7]-requested).abs()<5.1e-6)),True)
  self.check('hand_nominal_zero',bool((nominal[7:]==0).all()),True)
  qr,vr=e.initnoise_commands
  self.check('frame0_max_abs_q_minus_nominal_rad',bool((q-nominal).abs().max()<=.0100001),True)
  self.check('frame0_max_abs_velocity_rad_s',bool(v.abs().max()<=.01),True)
  self.check('requested_vs_measured_q_max_rad',float((q-qr).abs().max()),0.)
  self.check('requested_vs_measured_qdot_max_rad_s',float((v-vr).abs().max()),0.)
  np.savez_compressed(self.out/'commanded_frame0_initnoise_0p01.npz',q=qr.cpu().numpy(),qd=vr.cpu().numpy(),seeds=e.initnoise_seeds)
  self.check('actual_table_root_minus_nominal_max_m',float((e.root_state_tensor[e.table_indices,2]-e.cfg['env']['tableResetZ']).abs().max()),0.)
 def timer(self,e,prev,counts,old,step):
  hit=(counts>prev)&(old>0)
  if hit.any() and self.data['status']!='PASS':
   self.data.update(first_timer_probe_at_step=step,timer_before=old[hit].tolist(),hit_errors_m=e.keypoints_max_dist_fixed_size[hit].tolist())
   self.check('timer_after_real_waypoint',e.progress_buf[hit].tolist(),[0]*int(hit.sum()))
   self.check('effective_success_m',float(e.success_tolerance)*float(e.keypoint_scale),.015)
   assert 'frame0_max_abs_velocity_rad_s' in self.data['checks']
   self.data['status']='PASS';self.save()


