"""Shared, named O30 D-group drive contract for training and policy playback."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path


FIELDS = ('stiffness', 'damping', 'armature', 'effort', 'velocity', 'friction')


def load_named_drive(path, expected_sha256=None):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None:
        assert digest == expected_sha256, 'Named hand-drive CSV hash mismatch'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20 and len({r['joint'] for r in rows}) == 20
    result = {}
    for row in rows:
        assert row['joint'].startswith('o30_')
        values = dict(stiffness=float(row['D_Kp']), damping=float(row['D_Kd']),
                      armature=float(row['D_armature']), effort=float(row['effort_Nm']),
                      velocity=float(row['velocity_rad_s']), friction=0.)
        assert all(math.isfinite(v) for v in values.values())
        assert values['stiffness'] > 0 and values['damping'] > 0
        assert values['armature'] == 1e-4 and values['effort'] == values['velocity'] == 1.
        result[row['joint']] = values
    return result


def configure_named_drive(env, properties, names):
    """Apply after legacy defaults; never modify any arm channel."""
    import numpy as np
    from isaacgym import gymapi
    cfg = env.cfg['env']
    source = cfg.get('linkerNamedHandDriveCsv')
    if not source:
        return
    drive = load_named_drive(source, cfg['linkerNamedHandDriveSha256'])
    expected_hand = {n for n in env.linker_profile['joint_names'] if n.startswith('o30_')}
    assert set(drive) == expected_hand == {n for n in names if n.startswith('o30_')}
    assert len(names) == 27 and len(set(names)) == 27
    arm_indices = [i for i,n in enumerate(names) if n not in drive]
    assert len(arm_indices) == 7
    arm_before = properties[arm_indices].copy()
    for i, name in enumerate(names):
        if name in drive:
            for key, value in drive[name].items():
                properties[key][i] = value
            properties['driveMode'][i] = gymapi.DOF_MODE_POS
    assert np.array_equal(properties[arm_indices], arm_before), 'Arm parameters changed'
    assert np.all(properties['driveMode'] == gymapi.DOF_MODE_POS)
    assert env._linker_use_physx_armature is True
    env._named_drive_expected = properties.copy()
    env._named_drive_actor_count = 0
    env._named_drive_source = str(source)


def verify_actor_drive(env, env_ptr, actor):
    """Read back every created actor, including all 6,144 actors on each rank."""
    if not hasattr(env, '_named_drive_expected'):
        return
    import numpy as np
    names = env.gym.get_actor_dof_names(env_ptr, actor)
    assert names == env.linker_joint_names
    actual = env.gym.get_actor_dof_properties(env_ptr, actor)
    expected = env._named_drive_expected
    for field in (*FIELDS, 'lower', 'upper', 'driveMode', 'hasLimits'):
        assert np.array_equal(actual[field], expected[field]), ('Actor drive mismatch', field)
    if env._named_drive_actor_count == 0:
        env._named_drive_readback = {
            name: {field: (int(actual[field][i]) if field == 'driveMode' else float(actual[field][i]))
                   for field in (*FIELDS, 'lower', 'upper', 'driveMode')}
            for i,name in enumerate(names)}
    env._named_drive_actor_count += 1


def publish_actor_audit(env):
    if not hasattr(env, '_named_drive_expected'):
        return
    assert env._named_drive_actor_count == len(env.robots) == env.num_envs
    out = Path(os.environ['SIMTOOLREAL_RUN_DIR'])
    record = dict(status='PASS', verified_actors=env._named_drive_actor_count,
                  hand_joints=20, arm_joints=7, arm_parameters_unchanged=True,
                  use_physx_armature=env._linker_use_physx_armature,
                  csv_path=env._named_drive_source,
                  csv_sha256=env.cfg['env']['linkerNamedHandDriveSha256'],
                  named_dofs=env._named_drive_readback)
    (out/'actor_drive_readback.json').write_text(json.dumps(record, indent=2)+'\n')
    (out/'effective_named_drive.json').write_text(json.dumps(env._named_drive_readback, indent=2)+'\n')
