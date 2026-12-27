"""Periodic directional Chebyshev moments of the metal mask. No fields or response inputs."""
from pathlib import Path
import torch, numpy as np, time, json, hashlib,sys
O=Path(__file__).resolve().parent
V=O.parent/'staged_fusion_v5';P=O.parents[1]/'projects/cnn_fusion_33grid_only_20261209'
torch.set_num_threads(3)
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')
def mask(g,n,hist,aa,device):
 r=torch.tensor(g,dtype=torch.float32,device=device).reshape(-1,5,2,2)
 a=r[:,:,0];d=r[:,:,1]-a;length=d.norm(dim=2)
 edge=((d==0)&(a.abs()==4.5)).any(2)
 h=(5.25+.75*edge.float()) if hist else torch.full_like(length,4.5)
 grid=(torch.arange(n*aa,device=device)+.5)*(12/(n*aa))-6
 y,x=torch.meshgrid(grid,grid,indexing='ij')
 def b(v):return v[:,:,None,None]
 delta=(x-b(a[:,:,0]))*b(d[:,:,1])-(y-b(a[:,:,1]))*b(d[:,:,0])
 inds=(delta.abs()<=.75*b(length))&(b(length)>0)&(torch.maximum(x.abs(),y.abs())<=b(h))
 m=inds.any(1).float()
 return torch.nn.functional.avg_pool2d(m[:,None],aa)[:,0] if aa>1 else m
def kernel(n,mode,device):
 a=torch.fft.fftfreq(n,1/n,device=device);b=torch.fft.rfftfreq(n,1/n,device=device)
 y,x=torch.meshgrid(a,b,indexing='ij');r=(x*x+y*y).sqrt().clamp_min(1.e-5)
 xx,yy,xy=x*x/r**2,y*y/r**2,x*y/r**2
 xy[(x.abs()==n/2)|(y.abs()==n/2)]=0
 # Bounded Fourier multipliers, independent of the frequencies of measured responses.
 if mode=='angle':s=torch.ones_like(r);shift=0
 elif mode=='radial':s=(r/(.6*n)).clamp_max(1);shift=0
 elif mode=='soft':s=r/(r+3);shift=0
 elif mode=='coupled':
  t=torch.where(r>=.9,1/r,0.);s=(r/(.6*n)).clamp_max(1);shift=.07*(1-t)
  s=s*.93
 return xx*s+shift,yy*s+shift,xy*s
def moments(m,mode,K):
 n=m.shape[-1];xx,yy,xy=kernel(n,mode,m.device)
 m=m[:,None,None]
 z=m*torch.eye(2,device=m.device)[None,:,:,None,None]
 prev=None;out=[]
 for j in range(K):
  u=z.mean((-2,-1))
  out.append(torch.stack([u[:,0,0],u[:,1,1],(u[:,0,1]+u[:,1,0])*.5],1))
  if j==K-1:break
  a,b=torch.fft.rfft2(z).unbind(2)
  w=torch.fft.irfft2(torch.stack((xx*a+xy*b,xy*a+yy*b),2),s=(n,n))
  v=z-2*m*w
  prev,z=z,v if j==0 else 2*v-prev
 return torch.stack(out,-1)
spec={'classic':(48,True,1,['angle','radial','soft','coupled'],64),'window':(48,False,1,['angle','radial','soft','coupled'],64),'fine':(80,True,1,['radial','coupled'],104),'smooth':(64,True,3,['radial','coupled'],96)}
@torch.inference_mode()
def make(g,k,device):
 n,hist,aa,modes,K=spec[k];ans=[]
 for i in range(0,len(g),96):
  m=mask(g[i:i+96],n,hist,aa,device)
  ans.append(torch.stack([moments(m,mode,K) for mode in modes],1).cpu().numpy())
 x=np.concatenate(ans);assert np.isfinite(x).all() and abs(x).max()<1.01
 return x
def dev():
 z=np.load(P/'canonical_development.npz');ix=np.load(V/'index.npz')
 for k in ['gene','sample_id','units','split_group','split','physical_sha256']:np.testing.assert_array_equal(z[k],ix[k])
 assert sha(V/'index.npz')==read(V/'features.lock')['index']
 assert sha(V/'dev_features.npy')==read(V/'features.lock')['features']
 a=z['split'];assert (a==0).sum()==6163 and (a==1).sum()==1337
 b=ix['screen'];g=z['split_group']
 assert not set(g[a==0])&set(g[a==1]) and not set(g[a==1][b])&set(g[a==1][~b])
 return z,b
if __name__=='__main__':
 z,b=dev()
 manifest=dict(inputs='20 continuous geometric variables + deterministic geometry only; no teacher labels at prediction',prior=sha(V/'decision.json'),development=sha(P/'canonical_development.npz'),features=spec,shape=sha(O/'shape.py'),scope='6163 training, 678 development selection, 659 validation confirmation, 1308 historical after lock; D4 separated; no test selection',criterion='joint mean centered complex R2 > 0.90 on all 33x2',accept='new candidate improves selection and confirmation vs frozen v5; no physical relabeling',train='screen mechanism before paired replications, one final lock; stop for mechanisms behind control. no simulation')
 if (O/'protocol.json').exists():assert read(O/'protocol.json')==json.loads(json.dumps(manifest))
 else:write(O/'protocol.json',manifest)
 for name in sys.argv[1:] or spec:
  dst=O/(name+'.npy')
  if dst.exists():continue
  t=time.time();x=make(z['gene'],name,'cuda')
  a=z['gene'][:16].reshape(-1,10,2);g=np.stack([-a[:,:,1],a[:,:,0]],2).reshape(-1,20)
  rot=make(g,name,'cuda')
  diff=float(abs(rot-x[:16,:,[1,0,2],:]*np.array([1,1,-1])[None,None,:,None]).max())
  print(name,x.shape,'rotation max',diff,'seconds',round(time.time()-t,2),flush=True)
  assert diff<.001
  np.save(dst,x);write(O/(name+'.lock'),dict(sha=sha(dst),rotation_error=diff))

