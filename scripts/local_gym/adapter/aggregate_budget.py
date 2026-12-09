import os
"""Budget heterogeneous collision shapes without changing fixed tensor layouts."""

def asset_budget(gym, assets):
    bodies = [gym.get_asset_rigid_body_count(a) for a in assets]
    shapes = [gym.get_asset_rigid_shape_count(a) for a in assets]
    if len(set(bodies)) != 1:
        raise ValueError('Task tensors require uniform tool rigid-body counts')
    return bodies[0], max(shapes)
