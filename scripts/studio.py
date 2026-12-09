from pathlib import Path
import os,sys,math,json,time,subprocess as sp,csv,hashlib
import fcntl
import numpy as np
from scipy.spatial.transform import Rotation as R
v=Path(__file__).resolve().parents[1];P=Path('/home/ubuntu/projects/SimToolReal')
sys.path[:0]=[str(P/'inference_runs/checkpoint_10000_20261124/render_deps'),str(P/'evaluation_runs/checkpoint_15400_preview/render_dependencies')]
os.environ.update(LIBGL_ALWAYS_SOFTWARE='true',LP_NUM_THREADS='3',EGL_PLATFORM='surfaceless',MESA_SHADER_CACHE_DIR=str(v/'cache'),PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(v/'cache'),TMPDIR=str(v/'tmp'))
import cv2,moderngl as gl,fast_simplification as fs,trimesh,yourdfpy
from PIL import Image
cv2.setNumThreads(1)
W,H=1600,1200
ctx=gl.create_standalone_context(backend='egl',require=330,device_index=4)
assert 'llvmpipe' in ctx.info['GL_RENDERER'].lower()
ctx.enable(gl.DEPTH_TEST); ctx.depth_func='<='
def norm(u):return u/np.linalg.norm(u)
def view(eye,target):
 f=norm(np.asarray(target)-np.asarray(eye));s=norm(np.cross(f,[0,0,1]));u=np.cross(s,f);m=np.eye(4);m[:3,:3]=[s,u,-f];m[:3,3]=-m[:3,:3]@eye;return m
def camera():
 target=np.array([.36,.6275,1.03]);el=32.;horiz=3.20
 eye=target+[horiz,0,horiz*math.tan(math.radians(el))]
 fov=30.;f=1/math.tan(math.radians(fov/2));n,far=.1,9.
 p=np.zeros((4,4));p[0,0]=f*H/W;p[1,1]=f;p[2,2]=-(far+n)/(far-n);p[2,3]=-2*far*n/(far-n);p[3,2]=-1
 return p@view(eye,target),dict(pos=eye.tolist(),target=target.tolist(),vertical_fov_deg=fov,elevation_deg=el,center_plane_y_m=float(target[1]),width=W,height=H,msaa=4,fps=30,renderer=ctx.info['GL_RENDERER'])
VP,CAM=camera()
# Focus on the table and active wrist without moving the scene or parking arm.
x,y,w,h=332,370,720,540
frame_crop=np.eye(4)
frame_crop[0,0]=W/w;frame_crop[1,1]=H/h
frame_crop[0,3]=(W-2*x-w)/w;frame_crop[1,3]=(2*y+h-H)/h
VP=frame_crop@VP
CAM.update(closeup_sensor_window_xywh_px=[x,y,w,h],original_frame_wh_px=[W,H],magnification=W/w,framing='Off-axis close-up of operating hand and tabletop; parked arm stays in the scene.')
def pose(a):
 m=np.eye(4);m[:3,3]=a[:3];m[:3,:3]=R.from_quat(a[3:7]).as_matrix();return m
def put(p,k,m):p[k].write(np.ascontiguousarray(m.T,'f4').tobytes())
def rgb(c):return tuple(bytes.fromhex(c)[i]/255 for i in range(3))
vs='''#version 330
in vec3 p; in vec3 normal; uniform mat4 model,vp,lightvp; out vec3 n;out vec4 sh;
void main(){vec4 a=model*vec4(p,1);n=mat3(model)*normal;sh=lightvp*a;gl_Position=vp*a;}'''
frag='''#version 330
uniform vec3 paint;uniform sampler2D shadow;in vec3 n;in vec4 sh;out vec4 f;
void main(){vec3 N=normalize(n); vec3 L=normalize(vec3(.5,-.6,1.5));vec3 q=sh.xyz/sh.w*.5+.5;
float vis=0.; float bias=.00085+.001*(1.-max(dot(N,L),0.));
for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)vis+=step(q.z-bias,texture(shadow,q.xy+vec2(i,j)*.0022).r);
vis/=9.; float light=.74+.16*max(dot(N,L),0.)+.065*max(dot(N,normalize(vec3(.3,.8,.2))),0.)+.055*max(N.z,0.);
f=vec4(clamp(paint*light*(.82+.18*vis),0.,1.),1.);}'''
prog=ctx.program(vertex_shader=vs,fragment_shader=frag)
vdepth='''#version 330
in vec3 p;uniform mat4 mvp;void main(){gl_Position=mvp*vec4(p,1);}'''
dep=ctx.program(vertex_shader=vdepth,fragment_shader='#version 330\nvoid main(){}')
mask=ctx.program(vertex_shader=vdepth,fragment_shader='#version 330\nout float val;void main(){val=1.;}')
lc=np.array([.36,.625,.88]);le=lc+[1.,-1.2,3.];lp=np.diag([1/1.55,1/1.55,-2/6.,1.]);lp[2,3]=-1.;LV=lp@view(le,lc)
put(prog,'vp',VP);put(prog,'lightvp',LV);prog['shadow'].value=0
st=ctx.depth_texture((1024,1024));st.compare_func='';st.filter=(gl.LINEAR,gl.LINEAR);st.repeat_x=st.repeat_y=False
sf=ctx.framebuffer(depth_attachment=st)
fb=ctx.framebuffer(ctx.renderbuffer((W,H),components=3,samples=4),ctx.depth_renderbuffer((W,H),samples=4));resolve=ctx.simple_framebuffer((W,H),components=3)
mf=ctx.framebuffer(ctx.renderbuffer((W,H),components=1,samples=4));mr=ctx.framebuffer(ctx.renderbuffer((W,H),components=1))
def load_model(path,kind):
 u=yourdfpy.URDF.load(str(path),load_collision_meshes=False,build_collision_scene_graph=False);mats={}
 if kind in ('bench','arm'):
  prefix='parked_' if kind=='bench' else ''
  tcp=next(n for n in u.link_map if n.startswith(prefix+'AR5_') and n.endswith('_tcp'))
  palm=prefix+'o30_hand_base_link'
  mount=np.linalg.inv(u.scene.graph[tcp][0])@u.scene.graph[palm][0]
  assert np.allclose(mount[:3,3],[0,0,.035],atol=1e-7)
  sleeve=trimesh.creation.cylinder(radius=.022,height=.035,sections=48);sleeve.apply_translation([0,0,.0175])
  u.scene.add_geometry(sleeve,node_name=prefix+'display_mount',parent_node_name=tcp,geom_name=prefix+'display_mount_mesh')
 desk_visuals={u.scene.graph[node][1] for node in u.scene.graph.nodes_geometry if 'parked' not in (node+' '+str(u.scene.graph.transforms.parents.get(node,''))).lower()} if kind=='bench' else set()
 for label,mesh in u.scene.geometry.items():
  m=mesh.copy()
  if len(m.faces)>6000:
   m.merge_vertices();vv,ff=fs.simplify(np.asarray(m.vertices,dtype='d')*1000,m.faces,target_count=min(len(m.faces)-1,22000 if kind=='bench' and len(m.faces)>100000 else 6000));m=trimesh.Trimesh(vv/1000,ff,process=False)
  if label in desk_visuals:
   # The workbench has hard edges. Keep adjacent planar triangles at the same light level.
   verts=m.triangles.reshape(-1,3)
   normals=np.repeat(m.face_normals,3,axis=0)
   indices=np.arange(len(verts),dtype='i4')
  else:
   verts,normals,indices=m.vertices,m.vertex_normals,m.faces
  pos=ctx.buffer(np.ascontiguousarray(verts,'f4').tobytes());nor=ctx.buffer(np.ascontiguousarray(normals,'f4').tobytes());ix=ctx.buffer(np.ascontiguousarray(indices,'i4').tobytes())
  b=np.column_stack((m.bounding_box.vertices,np.ones(8)))
  mats[label]=(ctx.vertex_array(prog,[(pos,'3f','p'),(nor,'3f','normal')],ix),ctx.vertex_array(dep,[(pos,'3f','p')],ix),ctx.vertex_array(mask,[(pos,'3f','p')],ix),b)
 nodes=[(n,u.scene.graph.transforms.parents.get(n,'')) for n in u.scene.graph.nodes_geometry];return u,mats,nodes
def scene(model,base,kind,paint=None):
 u,meshes,nodes=model;out=[]
 for node,par in nodes:
  m,k=u.scene.graph[node];name=(node+' '+par).lower()
  parked='parked' in name
  if 'display_mount' in name:color=rgb('82909C')
  elif kind=='bench' and not parked:color=rgb('E2E4E8')
  elif 'o30' in name:color=rgb('68737E') if 'base' in name else rgb('53616D')
  elif kind=='tool':color=paint
  else:color=rgb('CFD5DC') if parked else rgb('D7DFE7')
  out.append((meshes[k],base@m,color,kind=='arm' or parked,par))
 return out
def screen_bounds(objs):
 arr=np.vstack([(VP@m@geo[3].T).T for geo,m,_,_,_ in objs]);assert arr[:,3].min()>0
 xy=arr[:,:2]/arr[:,3,None];xy=(xy*.5+.5)*[W,H]
 return np.r_[xy.min(0),xy.max(0)]
def render(shapes,ghost):
 sf.use();sf.clear(depth=1)
 for geo,m,c,_,_ in shapes:put(dep,'mvp',LV@m);geo[1].render()
 fb.use();fb.clear(*rgb('F2F3F7'),1,depth=1);st.use(0)
 for geo,m,c,_,_ in shapes:put(prog,'model',m);prog['paint'].value=c;geo[0].render()
 ctx.copy_framebuffer(resolve,fb)
 img=np.frombuffer(resolve.read(components=3,alignment=1),np.uint8).reshape(H,W,3).copy()
 bb=screen_bounds(ghost)
 x,y=np.maximum(0,np.floor(bb[:2]).astype(int)-5);x1,y1=np.minimum([W,H],np.ceil(bb[2:]).astype(int)+6);assert x1>x and y1>y
 roi=(int(x),int(y),int(x1-x),int(y1-y))
 mf.use();ctx.scissor=roi;mf.clear(0,0,0,0,viewport=roi)
 for geo,m,_,_,_ in ghost:put(mask,'mvp',VP@m);geo[2].render()
 ctx.scissor=None;ctx.copy_framebuffer(mr,mf)
 a=np.frombuffer(mr.read(viewport=roi,components=1,alignment=1),np.uint8).reshape(y1-y,x1-x)
 assert np.count_nonzero(a)>8,'empty ghost projection'
 dil=cv2.dilate(a,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
 patch=img[y:y1,x:x1];fill=a.astype('f4')[:,:,None]/255*.39;edge=(dil.astype('f4')-a)[:,:,None]/255*.91
 patch[:]=np.clip((patch*(1-fill)+np.array([96,210,201])*fill)*(1-edge)+np.array([6,118,133])*edge,0,255).astype('u1')
 return np.ascontiguousarray(img[::-1]),int((a>0).sum())
def main():
 rows=json.loads((v/'qa/candidates.json').read_text());ids=set(map(int,sys.argv[1:]));rows=[r for r in rows if 'filename'in r and r['id'] in ids]
 arm=bench=None
 for row in rows:
  idx=row['id'];dest=v/'videos'/row['filename'];receipt=v/'qa'/('%02d_verified.json'%idx)
  lock=(v/'tmp'/('%02d.lock'%idx)).open('a');fcntl.flock(lock,fcntl.LOCK_EX)
  if receipt.is_file():assert dest.is_file();continue
  z=np.load(v/'states'/('%02d.npz'%idx));n=len(z['q']);assert n==row['end_step'] and int(z['seed'])==row['seed']
  if arm is None:arm=load_model(str(z['arm_model']),'arm');bench=load_model(str(z['bench_model']),'bench')
  tool=load_model(str(z['asset']),'tool');names=z['joint_names'].tolist()
  a,t,g,p,q=[z[k] for k in ('robot','tool','goal','palm','q')];base=pose(a)
  static=scene(bench,pose(z['table']),'bench');parked=[o for o in static if o[3]]
  assert len(parked)>=25 and any('parked_o30' in o[-1] for o in parked)
  hold=screen_bounds(parked);mins=np.array([W,H,W,H]);minpix=1e9;fkerr=0.
  color=rgb(dict(brush='BF645C',eraser='C7A373',hammer='B97753',screwdriver='CA8637',marker='414954',spatula='929EAD')[row['tool']])
  frames=list(range(n))
  def frame(i):
   nonlocal mins,minpix,fkerr
   arm[0].update_cfg(dict(zip(names,q[i])));active=scene(arm,base,'arm')
   assert len(active)>=25
   palm=base@arm[0].scene.graph['o30_hand_base_link'][0]
   fkerr=max(fkerr,float(np.linalg.norm(palm[:3,3]-p[i,:3])));assert fkerr<.002,('FK mismatch',fkerr)
   real=scene(tool,pose(t[i]),'tool',color);ghost=scene(tool,pose(g[i]),'tool',color)
   hand=[shape for shape in active if 'o30' in shape[-1].lower()]
   assert len(hand)>=15
   b=screen_bounds(hand+real+ghost);marg=np.array([b[0],b[1],W-b[2],H-b[3]]);mins=np.minimum(mins,marg);assert mins.min()>12,('active hand or tool cropping',idx,i,mins)
   im,npix=render(static+active+real,ghost);minpix=min(minpix,npix);return im
  if os.environ.get('PREVIEW_ONLY'):
   for i in [0,130,160,190,n-1]:Image.fromarray(frame(i)).save(v/'qa'/('final_sample_%02d_%05d.png'%(idx,i)))
   print('FRAME TEST',idx,mins.tolist(),fkerr,minpix,hold);return
  tmp=v/'tmp'/(dest.stem+'.mp4');assert not tmp.exists() and not dest.exists()
  ff=Path(sys.executable).parent/'ffmpeg';probe=ff.with_name('ffprobe')
  proc=sp.Popen([str(ff),'-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1200','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=sp.PIPE)
  try:
   for i in frames:proc.stdin.write(frame(i).tobytes())
   proc.stdin.close();assert proc.wait()==0
  finally:
   if proc.poll() is None:proc.kill();proc.wait()
  stream=json.loads(sp.check_output([str(probe),'-v','error','-select_streams','v:0','-count_frames','-show_streams','-of','json',str(tmp)]))['streams'][0]
  assert (stream['codec_name'],stream['pix_fmt'],stream['width'],stream['height'],stream['r_frame_rate'],int(stream['nb_read_frames']))==('h264','yuv420p',W,H,'30/1',len(frames))
  tmp.rename(dest);payload=dict(row,width=W,height=H,fps=30,frames=len(frames),duration_sec=float(stream['duration']),camera=CAM,single_view=True,text_overlay=False,parked_visual_mesh_count=len(parked),minimum_margins_px=mins.tolist(),maximum_palm_fk_error_m=fkerr,minimum_ghost_pixels=minpix,codec='h264',sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),checkpoint_sha256='726e883c24fb3a2baeed72fd2207dede2b7d22260d96b4fd908e7a5eaf2b0609')
  receipt.write_text(json.dumps(payload,indent=2));print('VERIFIED',idx,dest.name,len(frames),time.strftime('%FT%T'),flush=True)
if __name__=='__main__':main()

