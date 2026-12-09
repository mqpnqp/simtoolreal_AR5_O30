
import math
import torch

RADIANS = math.pi / 180.0
WRIST_VERTICES_DEG = ((-23,90),(23,90),(60,49),(60,-49),(23,-90),(-23,-90),(-60,-49),(-60,49))

def project_wrist(wrist):
    """Project radian J6/J7 pairs to the nearest point in the xCore octagon."""
    q = wrist.abs()
    corner = wrist.new_tensor((60,90)) * RADIANS
    clipped = torch.minimum(q,corner)
    start = wrist.new_tensor((23,90)) * RADIANS
    edge = wrist.new_tensor((37,-41)) * RADIANS
    outside = 41*clipped[...,0] + 37*clipped[...,1] > 4273*RADIANS
    p = ((q-start)*edge).sum(dim=-1) / (edge*edge).sum()
    projected = start + p.clamp(0,1).unsqueeze(-1)*edge
    return torch.where(outside.unsqueeze(-1),projected,clipped) * wrist.sign()

