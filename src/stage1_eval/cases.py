"""Use the released DexToolBench asset and trajectory registration."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from dextoolbench.metadata import DEXTOOLBENCH_DATA_STRUCTURE
from dextoolbench.objects import NAME_TO_OBJECT
from protocol_2cm import map_trajectory


HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1]
TABLE_Z = 0.7687900066375732
CUSTOM_GROUPS = ("reorient",)


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Asset:
    path: Path
    scale: list
    digest: str
    vertices: np.ndarray


def tool_asset(dataset,tool,name):
    obj = NAME_TO_OBJECT[name]
    assert not obj.need_vhacd
    path = (dataset/"assets/urdf/dextoolbench"/tool/name/f"{name}_decomposed.urdf").resolve(strict=True)
    vertices = []
    for link in ET.parse(path).getroot().findall("link"):
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            mesh_path = path.parent / mesh.get("filename")
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = collision.find("origin")
            xyz, rpy = np.zeros(3), np.zeros(3)
            if origin is not None:
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            assert mesh_path.suffix == ".obj"
            v = np.asarray([line.split()[1:4] for line in mesh_path.read_text().splitlines()
                            if line.startswith("v ")], dtype=float)
            vertices.append(Rotation.from_euler("xyz", rpy).apply(v * scale) + xyz)
    return Asset(path, list(obj.scale), sha(path), np.concatenate(vertices))


def make_cases(group, seed, dataset, manifest, reorient):
    """Reconstruct a supplied historical manifest or schedule the 12 Stage 1 combinations."""
    registration = json.loads((RELEASE/"configs/stage1_registration.json").read_text())
    chosen = {
        (tool,name,task)
        for tool in ("hammer","marker","eraser")
        for name,tasks in DEXTOOLBENCH_DATA_STRUCTURE[tool].items()
        for task in tasks
    }
    if manifest is None:
        if group == "reorient":
            raise ValueError("Provide the archived reorientation cases via --cases")
        objects = [(tool,name,tasks) for tool,names in DEXTOOLBENCH_DATA_STRUCTURE.items()
                   if tool in ("hammer","marker","eraser") for name,tasks in names.items()]
        raw = [dict(tool=tool,object=name,task=tasks[variant],seed=seed+6*variant+i,replicate=1)
               for variant in range(2) for i,(tool,name,tasks) in enumerate(objects)]
    else:
        raw = json.loads(manifest.read_text())
    if not isinstance(raw,list) or not 0<len(raw)<=120:
        raise ValueError("Expected an ordered JSON list of 1 to 120 cases")
    if len({row["seed"] for row in raw}) != len(raw):
        raise ValueError("Each case must have its own seed")
    assets,cases,goals = {},[],[]
    for i,row in enumerate(raw):
        tool,name,task = (row[k] for k in ("tool","object","task"))
        allowed=DEXTOOLBENCH_DATA_STRUCTURE.get(tool,{}).get(name,[])
        lift=group=="reorient"
        if lift:
            ref = Path(row["registered_start_reference"])
            expected_task=ref.stem
            if task!="custom_reorient_90deg" or tool not in ("hammer","marker"):
                raise ValueError(f"Invalid Stage 1 in-hand case {(tool,name,task)}")
        else:
            expected_task=task
        if expected_task not in allowed or (tool,name,expected_task) not in chosen:
            raise ValueError(f"DexToolBench combination outside the selected Stage 1 tools: {(tool,name,task)}")
        rel=Path("dextoolbench/trajectories")/tool/name/(expected_task+".json")
        # Keep the archived reference identifier while loading the packaged asset.
        reference=dataset/"assets"/rel
        source=json.loads(reference.read_text())
        start, targets=map_trajectory(source["start_pose"], source["goals"], registration["source_xy"],
                                       registration["target_xy"], np.pi/2, TABLE_Z-.53)
        if name not in assets:
            assets[name]=tool_asset(dataset,tool,name)
        minimum_z=Rotation.from_quat(start[3:7]).apply(assets[name].vertices)[:,2].min()
        start[2]=TABLE_Z+.002-minimum_z
        if lift:
            targets=np.repeat(start[None,:],1+len(reorient["angles_deg"]),axis=0)
            targets[:,2]+=reorient["lift_m"]
        computed=dict(index=i,seed=int(row["seed"]),tool=tool,object=name,task=task,
                      replicate=int(row["replicate"]),initial_pose=start.tolist(),waypoints=len(targets)-int(lift),
                      registered_start_reference=rel.as_posix(),reference_sha256=sha(reference),
                      asset_sha256=assets[name].digest,lift_gate=lift,table_shift_m=0.,
                      pulse_direction=[0.,0.,0.],pulse_delay_steps=0,pulse_delta_v_m_s=0.)
        if manifest is not None:
            for field in ("registered_start_reference","reference_sha256","asset_sha256","waypoints","lift_gate",
                          "table_shift_m","pulse_direction","pulse_delay_steps","pulse_delta_v_m_s"):
                if row.get(field)!=computed[field]:
                    raise ValueError(f"Case {i} differs from the archived {field}")
            if not np.allclose(row["initial_pose"],computed["initial_pose"],atol=1e-12,rtol=0):
                raise ValueError(f"Case {i} start pose differs from its registration")
            if "source_index" in row:
                computed["source_index"]=row["source_index"]
        cases.append(computed)
        goals.append(targets)
    return cases,goals,assets
