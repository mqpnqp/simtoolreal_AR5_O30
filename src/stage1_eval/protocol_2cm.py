"""DexToolBench trajectory transform and event scoring."""
import numpy as np
from scipy.spatial.transform import Rotation

SUCCESS_DISTANCE_M = 0.02

def map_trajectory(start, goals, source_xy, target_xy, yaw_rad, dz_m):
    poses = np.vstack((start,goals)).astype(float)
    rotation = Rotation.from_euler("z", yaw_rad)
    anchor_in = np.r_[source_xy,0.]
    anchor_out = np.r_[target_xy,dz_m]
    poses[:,:3] = rotation.apply(poses[:,:3]-anchor_in) + anchor_out
    poses[:,3:7] = (rotation*Rotation.from_quat(poses[:,3:7])).as_quat()
    return poses[0], poses[1:]

def task_progress(reached, total):
    if not 0 <= reached <= total or total <= 0:
        raise ValueError((reached,total))
    return 100*reached/total

def score_events(reached, errors_m, total):
    reached = np.asarray(reached)
    errors = np.asarray(errors_m)[:len(reached)-1]
    advances = np.diff(reached)
    if reached[0] != 0 or len(errors) != len(advances):
        raise ValueError("invalid rollout trace")
    if np.any((advances<0) | (advances>1)):
        raise ValueError("waypoints must be credited sequentially")
    if np.any(~(errors[advances==1] < SUCCESS_DISTANCE_M)):
        raise ValueError("credited waypoint exceeds distance criterion")
    return task_progress(int(reached[-1]),total)
