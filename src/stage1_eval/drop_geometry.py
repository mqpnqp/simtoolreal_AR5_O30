"""Frozen Stage 1 whole-hand/tool envelope separation detector."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "assets"
TABLE_Z = 0.7687900066375732
SPAN = 12
GAP = .010


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axis_rotation(axis, angle):
    x,y,z = axis / np.linalg.norm(axis)
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    theta = np.asarray(angle)[..., None, None]
    return np.eye(3) + np.sin(theta)*skew + (1-np.cos(theta))*(skew@skew)


def quaternion_matrix(quat):
    x,y,z,w = (quat / np.linalg.norm(quat,axis=-1,keepdims=True)).T
    return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),axis=-1).reshape(-1,3,3)


def matvec(r, p):
    return np.einsum("...ij,...j->...i", r, p)


def xyz(node, field, default):
    return np.fromstring(default if node is None else node.get(field, default), sep=" ")


def origin(node):
    angle = xyz(node, "rpy", "0 0 0")
    r = axis_rotation([0,0,1],angle[2]) @ axis_rotation([0,1,0],angle[1]) @ axis_rotation([1,0,0],angle[0])
    return r,xyz(node,"xyz","0 0 0")


def box_parts(path, link):
    parts=[]
    paths=[]
    for collision in link.findall("collision"):
        mesh=collision.find("geometry/mesh")
        assert mesh is not None, (path,link.get("name"))
        mesh_path=path.parent/mesh.get("filename")
        verts=np.asarray([line.split()[1:4] for line in mesh_path.read_text().splitlines() if line.startswith("v ")],dtype=float)
        rot, off=origin(collision.find("origin"))
        verts=(verts*xyz(mesh,"scale","1 1 1"))@rot.T+off
        parts.append(verts)
        paths.append(mesh_path)
    return parts,paths


def bounds(parts):
    low=np.asarray([p.min(axis=0) for p in parts])
    high=np.asarray([p.max(axis=0) for p in parts])
    return (low+high)/2,(high-low)/2


def scene_models(assets):
    arm=assets/"ar5_o30_wrist_contact_patch_06mm/ar5_o30_right.urdf"
    root=ET.parse(arm).getroot()
    hand={}
    joints={}
    meshes=set()
    for link in root.findall("link"):
        name=link.attrib["name"]
        if name.startswith("o30_"):
            parts,files=box_parts(arm,link)
            if parts:
                hand[name]=bounds(parts)
                meshes.update(files)
    for joint in root.findall("joint"):
        name=joint.attrib["name"]
        parent=joint.find("parent").attrib["link"]
        child=joint.find("child").attrib["link"]
        fixed_rot,off=origin(joint.find("origin"))
        axis=xyz(joint.find("axis"),"xyz","1 0 0")
        joints[child]=(name,parent,fixed_rot,off,axis,joint.get("type"))
    tools={}
    for model in sorted((assets/"urdf/dextoolbench").glob("*/*/*_decomposed.urdf")):
        urdf=ET.parse(model).getroot()
        links=urdf.findall("link")
        assert len(links)==1 and not urdf.findall("joint")
        parts,files=box_parts(model,links[0])
        meshes.update(files)
        centers,extent=bounds(parts)
        tools[links[0].get("name")]=(centers,extent,np.unique(np.concatenate(parts),axis=0),digest(model))
    assert len(hand)==21 and tools
    mesh_sha=hashlib.sha256()
    for path in sorted(meshes,key=lambda p:p.relative_to(assets).as_posix()):
        mesh_sha.update(path.relative_to(assets).as_posix().encode()+b"\0"+bytes.fromhex(digest(path)))
    return hand,joints,tools,(len(meshes),mesh_sha.hexdigest())


def reconstruct(joints,names,q,robot_root,palm_rot,palm_world):
    mapping={name:i for i,name in enumerate(names)}
    bases={}
    def pose(link, stop):
        if link==stop:
            return np.eye(3),np.zeros(3)
        key=(link,stop)
        if key not in bases:
            name,parent,rot,off,axis,kind=joints[link]
            pr,pp=pose(parent,stop)
            r=rot if kind=="fixed" else rot@axis_rotation(axis,q[:,mapping[name]])
            bases[key]=(pr@r,pp+matvec(pr,off))
        return bases[key]
    palm="o30_hand_base_link"
    base=next(iter(joints.values()))[1]
    while base in joints:
        base=joints[base][1]
    robot_rot=quaternion_matrix(robot_root[None,3:7])[0]
    pr,pp=pose(palm,base)
    predicted=pp@robot_rot.T+robot_root[:3]
    fk=float(np.linalg.norm(predicted-palm_world,axis=1).max())
    angles=np.trace(np.swapaxes(palm_rot,1,2)@(robot_rot@pr),axis1=1,axis2=2)
    rotation_error=float(np.rad2deg(np.arccos(np.clip((angles-1)/2,-1,1))).max())
    assert fk<.002 and rotation_error<.12,(fk,rotation_error)
    return pose,fk,rotation_error


def tabletop(assets):
    path=assets/"pad99r4/bench_parked_left.urdf"
    collision=next(c for c in ET.parse(path).findall("./link/collision") if c.get("name")=="bench_table_tabletop")
    mesh=path.parent/collision.find("geometry/mesh").get("filename")
    points=np.asarray([s.split()[1:4] for s in mesh.read_text().splitlines() if s.startswith("v ")],float)
    top=points[points[:,2]>=points[:,2].max()-.001]
    assert abs(float(points[:,2].max())-TABLE_Z)<1e-7
    return top[:,:2].min(axis=0),top[:,:2].max(axis=0),digest(mesh)


def scene_trace(tr,q,robot,names,hand,joints,tool,table):
    centers,extent,verts,_=tool
    tool_r=quaternion_matrix(tr[:,5:9])
    goal_r=quaternion_matrix(tr[:,12:16])
    palm_r=quaternion_matrix(tr[:,19:23])
    tool_pos,goal_pos,palm=tr[:,2:5],tr[:,9:12],tr[:,16:19]
    tool_i=np.swapaxes(tool_r,1,2)
    to_tool=tool_i@palm_r
    hand_pos=matvec(tool_i,palm-tool_pos)
    pose,fk,rot_fk=reconstruct(joints,names,q,robot,palm_r,palm)
    gap_sq=np.full(len(tr),np.inf)
    for link,(box_center,box_extent) in hand.items():
        r,off=pose(link,"o30_hand_base_link")
        link_r=to_tool@r
        link_origin=hand_pos+matvec(to_tool,off)
        for c,e in zip(box_center,box_extent):
            center=link_origin + matvec(link_r,c)
            box_rad=matvec(np.abs(link_r),e)
            dc=np.maximum(np.abs(center[:,None,:]-centers[None,:,:])-box_rad[:,None,:]-extent[None,:,:],0)
            np.minimum(gap_sq,np.sum(dc*dc,axis=-1).min(axis=1),out=gap_sq)
    local_z=tool_r[:,2,:]@verts.T
    actual_bottom=local_z.min(axis=1)+tool_pos[:,2]-TABLE_Z
    footprint_bottom=np.full(len(tr),np.inf)
    lo,hi,_=table
    for begin in range(0,len(tr),256):
        sl=slice(begin,begin+256)
        tx=tool_r[sl,0,:]@verts.T+tool_pos[sl,0,None]
        ty=tool_r[sl,1,:]@verts.T+tool_pos[sl,1,None]
        inside=(lo[0]<=tx)&(tx<=hi[0])&(lo[1]<=ty)&(ty<=hi[1])
        footprint_bottom[sl]=np.min(np.where(inside,local_z[sl],np.inf),axis=1)+tool_pos[sl,2]-TABLE_Z
    goal_bottom=(goal_r[:,2,:]@verts.T).min(axis=1)+goal_pos[:,2]-TABLE_Z
    relative=matvec(np.swapaxes(palm_r,1,2),tool_pos-palm)
    return dict(gap=np.sqrt(gap_sq),actual_bottom=actual_bottom,footprint_bottom=footprint_bottom,goal_bottom=goal_bottom,relative=relative,
                relative_r=np.swapaxes(palm_r,1,2)@tool_r,tool_r=tool_r,fk=fk,rot_fk=rot_fk)


def windows(test,span=SPAN):
    c=np.r_[0,np.cumsum(test,dtype=int)]
    return np.flatnonzero(c[span:]-c[:-span]==span)


def classify(trace,signals,gap_limit):
    lift=trace[:,26]>0
    gap=signals["gap"]
    falls=np.flatnonzero(lift&(trace[:,4]<.10))
    events=[(int(falls[0]),"world_fall",int(falls[0]))] if falls.size else []
    possible_hold=np.maximum.accumulate(lift&(gap<=.005))
    for start in windows(lift&(gap>=gap_limit)):
        stop=start+SPAN-1
        if not start or not possible_hold[start-1]:
            continue
        obj=trace[start:stop+1,2:5]
        palm=trace[start:stop+1,16:19]
        delta_z=obj[-1,2]-obj[0,2]
        bottom=signals["footprint_bottom"][stop]
        near_table=-.015<=bottom<=.012
        goal=signals["goal_bottom"][stop]
        if delta_z<=-.025 and np.count_nonzero(np.diff(obj[:,2])<-.00035)>=8:
            kind="separated_fall"
        elif near_table and goal>=.025:
            kind="separated_on_table_aerial_target"
        elif near_table and np.linalg.norm(obj-obj[0],axis=1).max()<=.008 and np.linalg.norm(palm[-1]-palm[0])>=.020:
            kind="separated_stationary_tool_hand_retreated"
        else:
            continue
        events.append((int(stop),kind,int(start)))
        break
    return min(events) if events else (None,None,None)


def credited(tr,event,lift_gate):
    last=len(tr)-1 if event is None else event-1
    return max(0,int(tr[last,1])-lift_gate) if last>=0 else 0


def angle(r):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))


