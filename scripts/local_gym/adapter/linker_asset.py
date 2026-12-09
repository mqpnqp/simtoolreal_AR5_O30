import os
"""Isaac Gym adapter for the documented AR5/O30 simulation profile."""
import json
from pathlib import Path
from linker_contract import collision_masks, joint_permutation


def configure_asset(env, asset, properties):
    names = env.gym.get_asset_dof_names(asset)
    permutation = joint_permutation(names, env.linker_profile['joint_names'])
    env.linker_joint_names = names
    env.linker_canonical_to_gym = permutation
    # Native tensors/actions remain in Gym order; names and inverse mapping are exported.
    env.linker_default_arm = [env.linker_profile['arm_joint_pos'][name] for name in names[:7]]
    properties['stiffness'][:7] = 1000.
    properties['damping'][:7] = 4.
    properties['stiffness'][7:] = 2.
    properties['damping'][7:] = .1
    properties['effort'][7:] = 1.
    properties['velocity'][:] = 2.
    # Keep URDF arm effort/inertia; never apply KUKA gear/armature parameters.
    properties['armature'][:] = 0.
    # Explicit named contracts override legacy defaults for both training and playback.
    from named_hand_drive import configure_named_drive
    configure_named_drive(env, properties, names)
    target = (Path(os.environ['SIMTOOLREAL_RUN_DIR']) / 'joint_mapping.json')
    target.write_text(json.dumps(dict(gym_order=names,
        canonical_order=env.linker_profile['joint_names'], canonical_to_gym=permutation,
        lower=properties['lower'].tolist(), upper=properties['upper'].tolist(),
        stiffness=properties['stiffness'].tolist(), damping=properties['damping'].tolist(),
        effort=properties['effort'].tolist(), velocity=properties['velocity'].tolist(),
        hardware_driver_order='Not assumed; no hardware driver command is sent.'),indent=2))


def configure_collision(env, asset, friction, fingertip_friction):
    names = env.gym.get_asset_rigid_body_names(asset)
    masks = collision_masks(names,env.linker_profile['collision_exclusions'])
    indices = env.gym.get_asset_rigid_body_shape_indices(asset)
    props = env.gym.get_asset_rigid_shape_properties(asset)
    for name,index in zip(names,indices):
        for prop in props[index.start:index.start+index.count]:
            prop.filter = masks[name]
            if friction is not None: prop.friction = friction
            if name in env.fingertips and fingertip_friction is not None: prop.friction = fingertip_friction
    env.gym.set_asset_rigid_shape_properties(asset,props)
    (Path(os.environ['SIMTOOLREAL_RUN_DIR']) / 'collision_mapping.json').write_text(json.dumps(
        dict(body_names=names, masks=masks, exclusions=env.linker_profile['collision_exclusions'],
             active_collision_shapes=len(props), self_collision='enabled_except_exact_list'),indent=2))
