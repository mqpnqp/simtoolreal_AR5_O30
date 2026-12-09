# Differences from upstream SimToolReal

| Item | Upstream SimToolReal source default | This release |
|---|---|---|
| Active robot | KUKA iiwa14 + Sharpa | Right Linker AR5 08 + O30, 27 DoFs |
| Workbench | `urdf/table_narrow.urdf` | `assets/pad99r4/bench_parked_left.urdf`, table top 0.7687900 m |
| Robot asset | KUKA/Sharpa restricted URDF and its collision setup | 252 PhysX shapes, refined Link5–Link7 convex decomposition, fixed links retained, scoped AR5/O30 exclusions |
| Arm drive | Kp `[600,600,500,400,200,200,200]`, Kd `[27.027,27.027,24.672,22.067,9.753,9.148,9.148]`, simulated effort cap 300 N·m per joint | Epoch 71,950 training uses J1–J4 `1000/4` and J5–J7 `175/10`. The Stage 1 evaluation uses J1–J4 `600/40` and J5–J7 `175/10`. Effort caps are `[108,108,66,66,19,19,19]` N·m. |
| Hand drive | Sharpa per-joint properties | O30 named D gains, 1 N·m, 1 rad/s, armature 0.0001, DOF friction 0 |
| Nominal start and limits | Upstream KUKA nominal and joint bounds | AR5 palm-down IK start, J7 = 0°, J7 ±90°, joint J6/J7 octagon on resets and controller targets |
| Absolute target box in world frame | x [−0.35, 0.35], y [−0.2, 0.2], z [0.60, 0.95] m | x [0.38, 0.65], y [0.20, 0.60], z [0.9187900, 1.20] m |
| Goal resets | Native sample and delta methods | Native methods retained, delta distance 0.10 m and angle scale 90° |
| Training success dwell | 10 within-tolerance steps, consecutive setting off in upstream default | 10 consecutive steps |
| Robot observation/action queues | On, up to 2 steps each | Off |
| Object measurement queue | Up to 9 steps | One entry, current sample with original pose noise |
| Table height perturbation | ±0.01 m | 0 m |
| Contact surface coefficients | robot/object/table 0.5, fingertip 1.5 | Same settings |

Target boxes use their own simulator world frames. The migrated comparison box before X tightening was x [0.25, 0.65] with the same Y/Z bounds as the release. The tightened box retains 67.5% of that translated candidate volume. Within the 1,000-point seed 29113111 scan, 952 had an IK solution and 928 passed the PhysX endpoint check.

The release keeps the native shaping and asymmetric actor/critic. The training launcher checks the retained native methods against the packaged reference hashes. It adapts the named DoF, fingertip and palm mappings, changes wrist target/reset projection, and rejects reset poses with hand/table penetration. Policy joint order follows Gym. Fingertip observations follow thumb, index, middle, ring and pinky, matching the released profile. The release relocates paths, vendors only exercised assets, and removes hooks for discarded experiments. [Native method hashes](../configs/robot_71950/upstream_native_hashes.json) · [Epoch 71,950 resolved configuration](../configs/train_71950_resolved.yaml) · [Training and evaluation drive settings](../configs/train_vs_eval.md) · [Joint and drive readback](calibration/joint_mapping.json)

The tool and target use the same four local offsets in metres. They are `(a,b,c)`, `(a,b,-c)`, `(-a,-b,c)` and `(-a,-b,-c)`, with `(a,b,c) = (0.10575, 0.0226875, 0.020325)`. Transform each offset `k_i` to simulation coordinates with `p_tool + R(q_tool) k_i` for the actual tool and `p_goal + R(q_goal) k_i` for the waypoint, using `xyzw` quaternions. Stage 1 credits a waypoint when the largest of the four paired Euclidean distances is at most 1.50 cm in one control step. [Keypoint frames and scoring](asset_and_mapping.md#tool-and-target-keypoints) · [Archived batch paths and checksums](../evaluation/raw_logs/trace_receipts.json)

## Stage 1 evidence scope

| Evidence | Archived coverage |
| --- | --- |
| Independent retest | 10 rollouts each for `claw_hammer/swing_down`, `sharpie_marker/write_c` and `handle_eraser/wipe_smile`. These 30 rollouts support the three-task geometric metrics. |
| Paired screening | 10 historical screening rollouts each for `mallet_hammer/swing_down`, `staples_marker/write_c` and `flat_eraser/wipe_smile`. Their results provide same-task comparisons on second objects and are excluded from the 30-rollout independent retest. |
| Startup smoke test | All 120 recorded runs across the 12 object–task combinations passed the 12-control-step startup check. Both archived smoke batches retain overall runtime gate status `PENDING`. The gate requires an observed waypoint advance and timer reset for `PASS`. |

The packaged action map and runtime readback cover all 27 action entries and 20 O30 joints. Hardware SDK channel mapping remains unverified. [Action and joint mapping](asset_and_mapping.md#joint-order-and-limits) · [Evaluation and smoke commands](../REPRODUCE.md#评估与统计)
