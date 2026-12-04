import sys,json,struct,collections
from pathlib import Path
sys.path.insert(0,str(Path('.tools').resolve()))
import rhino3dm as r
import numpy as np
m=r.File3dm.Read(r'C:\Users\Brayan\OneDrive\Escritorio\MAVI.3dm')
groups=collections.defaultdict(lambda:[[],[]]); missing=collections.Counter(); anchors=[]
reconstructed=0
def extrusion_mesh(g):
 c=g.Profile3d(0,0); poly=c.TryGetPolyline()
 if poly:points=[[v.X,v.Y,v.Z] for v in poly]
 else:
  domain=c.Domain;points=[[p.X,p.Y,p.Z] for p in [c.PointAt(domain.T0+(domain.T1-domain.T0)*i/128) for i in range(129)]]
 p=np.array(points,dtype=float)
 if np.linalg.norm(p[0]-p[-1])<1e-7:p=p[:-1]
 # Remove repeated vertices before triangulating the profile.
 p=np.array([v for i,v in enumerate(p) if i==0 or np.linalg.norm(v-p[i-1])>1e-8])
 delta=np.array([g.PathEnd.X-g.PathStart.X,g.PathEnd.Y-g.PathStart.Y,g.PathEnd.Z-g.PathStart.Z]);drop=int(np.argmax(np.abs(delta)));q=np.delete(p,drop,axis=1)
 def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
 area=sum(q[i,0]*q[(i+1)%len(q),1]-q[(i+1)%len(q),0]*q[i,1] for i in range(len(q)))
 order=list(range(len(p)));order=order if area>0 else order[::-1];tris=[]
 while len(order)>3:
  found=False
  for i,b in enumerate(order):
   a=order[i-1];cidx=order[(i+1)%len(order)]
   if cross(q[a],q[b],q[cidx])<=1e-10:continue
   if any(cross(q[a],q[b],q[k])>=-1e-10 and cross(q[b],q[cidx],q[k])>=-1e-10 and cross(q[cidx],q[a],q[k])>=-1e-10 for k in order if k not in (a,b,cidx)):continue
   tris.append((a,b,cidx));order.pop(i);found=True;break
  if not found:raise RuntimeError('Unable to triangulate extrusion profile')
 if len(order)==3:tris.append(tuple(order))
 mesh=r.Mesh();n=len(p)
 for v in np.vstack([p,p+delta]):mesh.Vertices.Add(*v)
 for a,b,cidx in tris:mesh.Faces.AddFace(cidx,b,a);mesh.Faces.AddFace(a+n,b+n,cidx+n)
 for i in range(n):j=(i+1)%n;mesh.Faces.AddFace(i,j,j+n,i+n)
 return mesh
for o in m.Objects:
 g=o.Geometry; meshes=[]
 if isinstance(g,r.Extrusion):
  mesh=g.GetMesh(r.MeshType.Render)
  if not mesh:mesh=extrusion_mesh(g);reconstructed+=1
  if mesh:meshes.append(mesh)
 elif isinstance(g,r.Brep):
  meshes=[f.GetMesh(r.MeshType.Render) for f in g.Faces];meshes=[x for x in meshes if x]
 elif isinstance(g,r.Mesh):meshes=[g]
 if not meshes:
  missing[type(g).__name__]+=1;continue
 points=[]
 for mesh in meshes:
  vs=[[v.X,v.Y,v.Z] for v in mesh.Vertices]; offset=len(groups[o.Attributes.LayerIndex][0]);groups[o.Attributes.LayerIndex][0].extend(vs);points.extend(vs)
  for f in mesh.Faces:
   a,b,c,d=f;groups[o.Attributes.LayerIndex][1].extend([a+offset,b+offset,c+offset])
   if c!=d:groups[o.Attributes.LayerIndex][1].extend([a+offset,c+offset,d+offset])
 if o.Attributes.LayerIndex==4 and points:
  p=np.array(points); anchors.append({'position':((p.min(0)+p.max(0))/2).tolist(),'id':str(o.Attributes.Id)})
allp=np.array([v for vs,inds in groups.values() for v in vs]);center=(allp.min(0)+allp.max(0))/2
blob=bytearray();views=[];access=[];nodes=[];meshes=[];mats=[]
def add(arr,typ,component):
 while len(blob)%4:blob.append(0)
 start=len(blob);blob.extend(arr.tobytes());views.append({'buffer':0,'byteOffset':start,'byteLength':arr.nbytes})
 item={'bufferView':len(views)-1,'componentType':component,'count':len(arr),'type':typ}
 if typ=='VEC3':item.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
 access.append(item);return len(access)-1
for li,(vs,inds) in groups.items():
 # Rhino Z-up to glTF Y-up, centered for stable orbit controls.
 p=np.array(vs)-center;p=p[:,[0,2,1]];p[:,2]*=-1;p=p.astype('<f4')
 pa=add(p,'VEC3',5126);ia=add(np.array(inds,dtype='<u4'),'SCALAR',5125)
 shade=.64 if li==0 else (.40 if li==4 else .72)
 mats.append({'name':m.Layers.FindIndex(li).Name,'pbrMetallicRoughness':{'baseColorFactor':[shade,shade,shade,1],'metallicFactor':.25 if li!=0 else 0,'roughnessFactor':.7},'doubleSided':True})
 meshes.append({'primitives':[{'attributes':{'POSITION':pa},'indices':ia,'material':len(mats)-1}]})
 nodes.append({'name':m.Layers.FindIndex(li).Name,'mesh':len(meshes)-1,'extras':{'layerIndex':li,'initialVisible':m.Layers.FindIndex(li).Visible}})
doc={'asset':{'version':'2.0','generator':'MAVI cached Rhino mesh export'},'scene':0,'scenes':[{'nodes':list(range(len(nodes)))}],'nodes':nodes,'meshes':meshes,'materials':mats,'buffers':[{'byteLength':len(blob)}],'bufferViews':views,'accessors':access}
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*((-len(j))%4);blob+=b'\0'*((-len(blob))%4)
out=Path('mavi-web/dist/assets');out.mkdir(parents=True,exist_ok=True)
(out/'mavi.glb').write_bytes(struct.pack('<III',0x46546c67,2,12+8+len(j)+8+len(blob))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(blob),0x004e4942)+blob)
for a in anchors:
 p=np.array(a['position'])-center;a['position']=[p[0],p[2],-p[1]]
# Group nearby connection components into one selectable junction.
unique=[]
for a in anchors:
 if all(np.linalg.norm(np.array(a['position'])-np.array(b['position']))>.65 for b in unique):unique.append(a)
(out/'junctions.json').write_text(json.dumps(unique),encoding='utf8')
print(json.dumps({'missing':dict(missing),'reconstructedExtrusions':reconstructed,'layers':len(groups),'vertices':len(allp),'junctions':len(unique),'bounds':[allp.min(0).tolist(),allp.max(0).tolist()],'bytes':(out/'mavi.glb').stat().st_size}))

