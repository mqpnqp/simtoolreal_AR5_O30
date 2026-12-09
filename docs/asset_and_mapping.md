# Assets and O30 mapping

The simulated primary robot combines AR5 08 `AR5_5_08R_W4C4A6` and the right O30i LinkerHand `urdf_0803-right`. The active URDF references the final convex OBJ files and original visual meshes. Its fixed joints remain uncollapsed for body naming and collision filters. The active actor has 252 PhysX collision shapes, including 65 on Link5 and 99 on Link7. The readback lists 33 excluded link pairs, with Link5–Link7 collision enabled. The bench includes the parked left AR5 and O30 as fixed geometry with zero controllable DoFs. [Right AR5 + O30 URDF](../assets/ar5_o30_wrist_contact_patch_06mm/ar5_o30_right.urdf) · [Bench URDF](../assets/pad99r4/bench_parked_left.urdf) · [Collision readback](calibration/collision_mapping.json)

## Mount, palm and fingertip frames

Both simulated TCP-to-hand-base mounts translate by `[0, 0, 0.035]` m along the local TCP Z axis with rpy `[0, 0, 0]` rad. This mount is a simulation assumption. The nominal right-arm reset pose is `[1.1345441, 0.50801945, -0.29103904, 1.56446945, -1.35818070, -0.55850536, 0]` rad. Nominal O30 joint targets are zero radians before reset noise. The profile records the base pose, link names and offsets. [Robot profile](../configs/robot_71950/robot_profile.json)

| Reference | Local xyz in metres |
|---|---|
| Palm `o30_hand_base_link` | [−0.000778366, 0.0000695940, 0.0498023194] |
| Thumb distal | [−0.0000520977, 0.0094490512, −0.0041826549] |
| Index distal | [−0.0041496935, 0.0000295592, 0.0095250814] |
| Middle distal | [−0.0041496935, 0.0000295592, 0.0095250814] |
| Ring distal | [−0.0041496935, 0.0000295592, 0.0095250814] |
| Pinky distal | [−0.0041496935, 0.0000295592, 0.0095250814] |

Each offset is expressed in its named link frame. The observation point in simulation coordinates is the link origin plus the link rotation applied to its local offset.

## Tool and target keypoints

The tool and target poses use `[x, y, z, qx, qy, qz, qw]` in simulation environment coordinates, with positions in metres and quaternions in `xyzw` order. Keypoints are defined in tool-local coordinates. The tool-local frame starts at the origin of the simulated tool actor. The target-local frame starts at the origin of the registered waypoint pose and uses the same four coordinate triples. For each frame, rotate the local offsets by its own quaternion before adding its origin. These poses and the maximum distance are recorded in the [raw evaluation batches](../evaluation/raw_logs/).

For scoring, `fixedSize = [0.141, 0.03025, 0.0271]` m and `keypointScale = 1.5` give local half-extents `h = [0.10575, 0.0226875, 0.020325]` m. The four local offsets `k_i` are `h` multiplied componentwise by `[+1,+1,+1]`, `[+1,+1,-1]`, `[-1,-1,+1]` and `[-1,-1,-1]`, in that order.

For each corresponding point, the tool position is `p_tool + R(q_tool) k_i` and the target position is `p_goal + R(q_goal) k_i`. A waypoint reaches the geometric threshold when the maximum of the four Euclidean distances is **≤ 0.015 m in one control step**. The native threshold is `evalSuccessTolerance × keypointScale = 0.01 × 1.5`. Policy observations use tool-size keypoints and express their offsets from the palm centre or the corresponding target points in environment axes. [Keypoint implementation](../src/isaacgymenvs/tasks/simtoolreal/env.py) · [1.50 cm evaluation YAML](../configs/selection_formal_0_30_resolved.yaml) · [Waypoint check](../src/stage1_eval/protocol.py)

DexToolBench starts and waypoints share a +90° yaw about simulation Z, an XY anchor change and a Z translation from the reference table to the 0.768790 m bench. The registered initial tool height is then adjusted so its lowest collision vertex clears the tabletop by 2 mm. [Registration parameters](../configs/stage1_registration.json) · [Case registration](../src/stage1_eval/cases.py)

## Joint order and limits

The 27 policy action entries are seven arm joints followed by four joints each for the index, middle, pinky, ring and thumb. The robot profile uses arm, thumb, index, middle, ring and pinky order. The 20 O30 rows agree with the URDF joint definitions and archived PhysX actor readback. They record local joint axes, nominal zeros, mimic attributes, child-link mass and inertia, authored limits and effective drive values. A blank authored dynamics or mimic field indicates the URDF omitted that attribute. Hardware SDK channel mapping, encoder alignment and physical coupling remain unverified. [O30 joint map](o30_joint_map.csv) · [27-action order readback](calibration/joint_mapping.json)

`o30_ring_mcp_roll` retains the authored 0 effort and velocity entries in the URDF for provenance. The named D contract gives it positive PhysX limits of 1 N·m and 1 rad/s, with stiffness and damping in the CSV. The other joints also use the named runtime settings. The project values describe the simulator and require separate hardware validation before hardware use.

The independent URDF limits are ±60° for J6 and ±90° for J7. The final octagon vertices for (J6°, J7°) are `(-23,90), (23,90), (60,49), (60,-49), (23,-90), (-23,-90), (-60,-49), (-60,49)`. The runtime applies this projection to wrist targets and resets. [Wrist configuration](../configs/robot_71950/candidate.json) · [Projection code](../src/experiments/qualified_wrist_full_scale_20261129/wrist_control.py) · [Linker controller source](https://github.com/linker-bot/linker-sim-assets/blob/main/arms/ar5_08/controller.yaml)
