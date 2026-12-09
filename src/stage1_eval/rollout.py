"""Collect simulator truth and audit each waypoint transition."""
import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from noise import quat_rotate
from protocol import THRESHOLD_M, strict_arrival


def write_rows(out, rows):
    with (out / "rollouts.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    with (out / "rollouts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def report_episode(case, trace, step, pulse, stop):
    # Columns are documented in the NPZ and represent post-physics truth.
    error, counts = trace[:, 0], trace[:, 1].astype(int)
    tool, goal, palm, tcp = trace[:, 2:9], trace[:, 9:16], trace[:, 16:23], trace[:, 23:26]
    lift = trace[:, 26] > 0
    first_lift = int(np.argmax(lift)) if lift.any() else None
    separation = np.linalg.norm(tool[:, :3] - palm[:, :3], axis=1)
    start_z = case["initial_pose"][2]
    goal_is_aerial = goal[:, 2] > start_z + .065
    below_table = tool[:, 2] <= start_z + .025
    lost = bool((lift & (tool[:, 2] < .1)).any())
    if first_lift is not None:
        grasp_distance = min(separation[first_lift:min(len(trace), first_lift + 15)])
        detached = lift & below_table & goal_is_aerial & (separation > grasp_distance + .04)
        if len(detached) >= 12:
            lost |= bool((np.convolve(detached, np.ones(12, dtype=int), mode="valid") == 12).any())

    goal_angle = (Rotation.from_quat(goal[:, 3:]) * Rotation.from_quat(tool[:, 3:]).inv()).magnitude()
    position_error = np.linalg.norm(tool[:, :3] - goal[:, :3], axis=1)
    hits = np.flatnonzero(np.diff(np.r_[0, counts]))
    lift_gate = int(case["lift_gate"])
    arrivals = []
    prev = 0
    for index, frame in enumerate(hits):
        assert strict_arrival(float(error[frame])), (case["index"], frame, error[frame])
        arrivals.append(dict(waypoint=index + 1 - lift_gate, kind="pickup" if not index and lift_gate else "task",
                             control_step=int(frame + 1), maximum_keypoint_error_m=float(error[frame]),
                             dwell_steps=int(frame + 1 - prev)))
        prev = frame + 1
    reached = max(0, len(hits) - lift_gate)
    assert reached <= case["waypoints"] and int(counts[-1]) == len(hits)
    complete = reached == case["waypoints"]
    if complete:
        failure = None
    elif lost:
        failure = "中途滑脱"
    elif not lift.any() and not hits.size and tool[:, 2].max() - start_z < .06:
        failure = "抓空"
    elif len(trace) >= 30 and np.count_nonzero((position_error[-30:] < .035) &
                                               (goal_angle[-30:] > np.deg2rad(120))) >= 24:
        failure = "姿态翻转"
    else:
        failure = "超时未达"

    steady = []
    bounds = np.r_[0, hits + 1, len(trace)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left > 120:
            steady.append(float(position_error[max(left + 120, right - 60):right].mean()))

    motion = None
    if lift_gate and hits.size:
        anchor = hits[0]
        palm_rot = Rotation.from_quat(palm[anchor:, 3:])
        tool_rot = Rotation.from_quat(tool[anchor:, 3:])
        relative_rot = palm_rot.inv() * tool_rot
        relative_pos = palm_rot.inv().apply(tool[anchor:, :3] - palm[anchor:, :3])
        degrees = np.rad2deg((relative_rot * relative_rot[0].inv()).magnitude())
        translations = np.linalg.norm(relative_pos - relative_pos[0], axis=-1)
        tcp_displacements = np.linalg.norm(tcp[anchor:] - tcp[anchor], axis=-1)
        motion = dict(relative_rotation_peak_deg=float(degrees.max()),
                      relative_rotation_final_deg=float(degrees[-1]),
                      relative_translation_peak_m=float(translations.max()),
                      relative_translation_final_m=float(translations[-1]),
                      tcp_displacement_peak_m=float(tcp_displacements.max()),
                      tcp_displacement_final_m=float(tcp_displacements[-1]))

    recovery = None
    if 0 < pulse <= step:
        after = hits[hits + 1 >= pulse]
        recovery = dict(trigger_step=int(pulse),
                        recovered_to_next_waypoint=bool(after.size),
                        recovery_steps=int(after[0] + 1 - pulse) if after.size else None,
                        peak_first_second_displacement_m=float(np.linalg.norm(
                            tool[pulse - 1:min(len(tool), pulse + 59), :3] - tool[pulse - 2, :3], axis=-1).max()))

    return dict(case, end_step=int(step), native_stop=stop, reached=reached, progress=reached / case["waypoints"],
                complete=complete, drop=lost, failure_type=failure, lifted=bool(lift.any()),
                first_native_lift_step=None if first_lift is None else first_lift + 1, arrivals=arrivals,
                steady_waypoint_position_lag_m=float(np.mean(steady)) if steady else None,
                terminal_position_error_m=float(position_error[-1]), terminal_orientation_error_deg=float(np.rad2deg(goal_angle[-1])),
                reorientation=motion, pulse_recovery=recovery)


@torch.no_grad()
def roll_out(player, noise, cases, out, group, smoke_steps, tcp_link):
    env = player.env
    n, device = len(cases), env.device
    mass = torch.tensor([env.gym.get_actor_rigid_body_properties(e, obj)[0].mass
                         for e, obj in zip(env.envs, env.objects)], device=device)
    env.stress_pulse_mask = torch.zeros(n, dtype=torch.bool, device=device)
    delays = torch.tensor([row["pulse_delay_steps"] for row in cases], device=device)
    directions = torch.tensor([row["pulse_direction"] for row in cases], device=device)
    speed = torch.tensor([row["pulse_delta_v_m_s"] for row in cases], device=device)
    env.stress_force = (mass * speed / env.dt)[:, None] * directions
    tcp_index = env.rigid_body_name_to_idx.get("robot/" + tcp_link, -1)
    # The fixed arm-TCP to released hand-base mount is [0, 0, 0.035] m.
    tcp_mount = torch.tensor([[0., 0., .035]], device=device)
    obs = player.env_reset(env)
    player.get_batch_size(obs, 1)
    player.reset()
    ids = torch.arange(n, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    pickup_step = torch.zeros(n, dtype=torch.int64, device=device)
    triggered = torch.zeros_like(pickup_step)
    end = np.zeros(n, dtype=np.int64)
    reason = [""] * n
    frames = []
    q_frames = []
    extra=[]
    if group=='reorient':
        from isaacgym import gymtorch
        force=gymtorch.wrap_tensor(env.gym.acquire_net_contact_force_tensor(env.sim)).view(n,-1,3)
        np.save(out/'palm_offset.npy',env.palm_offset)
    limit = 600 * max(row["waypoints"] + int(row["lift_gate"]) for row in cases) + 1
    for step in range(1, (smoke_steps or limit) + 1):
        prev = env.successes.long().clone()
        old_timer=env.progress_buf.clone()
        if step == 1:
            action = torch.zeros((n, env.num_actions), device=device)
        else:
            env.reset_buf.zero_()
            action = player.get_action(noise(obs), is_deterministic=True)
        if group.startswith("impulse"):
            at_pulse = active & (pickup_step > 0) & (step == pickup_step + delays)
            triggered[at_pulse] = step
            env.stress_pulse_mask = at_pulse
        obs, _, done, _ = player.env_step(env, action)
        if step == 1:
            assert hasattr(env, "stress_initial")
            initial = env.stress_initial.cpu().numpy()
            expected = np.asarray([row["initial_pose"] for row in cases], dtype=np.float32)
            np.testing.assert_array_equal(initial[:, 54:61], expected)
            np.testing.assert_array_equal(initial[:, 27:54], env.initnoise_commands[1].cpu().numpy())
            np.save(out / "measured_initial_states.npy", initial)
            if group.startswith("table_"):
                env.gym.refresh_actor_root_state_tensor(env.sim)
                measured_table_z = env.root_state_tensor[env.table_indices, 2].cpu().numpy()
                np.testing.assert_allclose(measured_table_z, initial[:, 69], rtol=0, atol=1e-7)
                np.save(out / "measured_table_root_z.npy", measured_table_z)
            env.stress_started = True
            print("START_POLICY", n, flush=True)
        error = env.keypoints_max_dist_fixed_size
        counts = env.successes.long()
        expected_goal = env.stress_goals[ids[active], prev[active]]
        assert torch.equal(env.goal_states[active, :7], expected_goal)
        assert torch.equal((counts - prev)[active], strict_arrival(error[active]).long()), (
            "native and strict ground-truth transitions disagree", step)
        assert torch.isfinite(error[active]).all() and torch.isfinite(action[active]).all()
        env.parity_gate.timer(env,prev,counts,old_timer,step)
        first_hit = active & (counts == 1) & (prev == 0)
        pickup_step[first_hit] = step
        complete = active & (counts == env.stress_counts)
        done = active & done.reshape(-1).to(device).bool()
        terminal = complete | done
        if terminal.any():
            failed = done & ~complete
            codes = torch.where(complete, 1, torch.where(
                failed & (env.object_state[:, 2] < .1), 2, torch.where(
                    failed & (env.progress_buf >= env.max_episode_length - 1), 3, 4)))
            labels = {1: "completed", 2: "world_fall", 3: "waypoint_timeout", 4: "simulator_stop"}
            for i in terminal.nonzero(as_tuple=True)[0].tolist():
                end[i] = step
                reason[i] = labels[int(codes[i])]
        tcp = (env.rigid_body_states[:, tcp_index, :3] if tcp_index >= 0 else
               env._palm_pos - quat_rotate(env._palm_rot, tcp_mount))
        frame = torch.cat((error[:, None], counts[:, None], env.object_state[:, :7],
                           env.goal_states[:, :7], env._palm_state[:, :7], tcp,
                           env.lifted_object[:, None]), dim=-1)
        if group=='reorient':
            env.gym.refresh_net_contact_force_tensor(env.sim)
            extra.append(torch.cat([env.arm_hand_dof_vel,action,env.fingertip_pos_offset.flatten(1),
                         force[:,env.fingertip_handles,:].flatten(1)],1).cpu().numpy().copy())
        frames.append(frame.cpu().numpy().copy())
        q_frames.append(env.arm_hand_dof_pos.cpu().numpy().copy())
        active[terminal] = False
        env.reset_goal_buf[~active] = 0
        env.near_goal_steps[~active] = 0
        env.successes[~active] = torch.where(terminal, counts, prev)[~active].to(env.successes.dtype)
        if step % 300 == 0 or not active.any():
            print("STEP", step, "finished", int((~active).sum()), "credited", int(env.successes.sum()), flush=True)
        if not active.any():
            break
    if smoke_steps is not None:
        return dict(smoke_control_steps=len(frames), envs=n, completed=False)
    assert not active.any() and np.all(end > 0)
    if extra: np.savez_compressed(out/'inhand_state_initnoise_0p01.npz',qd_action_tipxyz_tipnetforce=np.asarray(extra))
    traces = np.asarray(frames)
    pulse = triggered.cpu().numpy()
    np.savez_compressed(out/"render_states.npz", q=np.asarray(q_frames),
                        robot_initial_root=env.root_state_tensor[env.robot_indices,:7].cpu().numpy())
    np.savez_compressed(out / "truth_trace.npz", readings=traces, end_step=end, pulse_step=pulse,
                        columns=np.asarray(["max_fixed_keypoint_m", "native_goal_count",
                                            "tool_xyz_xyzw[7]", "goal_xyz_xyzw[7]", "palm_xyz_xyzw[7]",
                                            "tcp_xyz[3]", "native_lift_latched"]))
    rows = []
    forces = env.stress_force.cpu().numpy()
    masses = mass.cpu().numpy()
    for i, row in enumerate(cases):
        episode = report_episode(row, traces[:end[i], i], end[i], pulse[i], reason[i])
        episode.update(group=group, mass_kg=float(masses[i]), pulse_force_n=forces[i].tolist(),
                       pulse_impulse_n_s=(forces[i] * env.dt).tolist())
        rows.append(episode)
    write_rows(out, rows)
    arrivals = [hit["maximum_keypoint_error_m"] for row in rows for hit in row["arrivals"]]
    maximum = max(arrivals, default=None)
    assert maximum is None or maximum <= THRESHOLD_M
    return dict(envs=n, completed=True, verified_arrivals=len(arrivals), maximum_arrival_error_m=maximum,
                tcp_source=tcp_link if tcp_index >= 0 else "released hand-base mount transform")
