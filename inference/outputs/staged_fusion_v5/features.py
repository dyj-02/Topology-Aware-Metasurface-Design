from pathlib import Path
import sys,torch,numpy as np,json
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O/'stage1/model'))
from field_inference import FieldModel
from engine import build_input,turn
from geometry import encode
import torch.nn.functional as F
torch.set_num_threads(3)
def load_top(z,t):
 for k in ['gene','split']:np.testing.assert_array_equal(z[k],t[k])
 return np.stack([t[k] for k in json.loads((O/'stage1/model/topology.json').read_text(encoding='utf-8-sig'))],1).astype('f')
def at(m,x,h):
 a,b,c,g=m.features(x)
 gamma,beta=m.hint(h).chunk(2,1)
 c=c*(1+gamma[:,:,None,None]*.35)+beta[:,:,None,None]*.35
 v=m.fuse(torch.cat([b,F.interpolate(c,scale_factor=2)],1))
 u=m.field(torch.cat([a,F.interpolate(v,scale_factor=2)],1))
 state=m.context(torch.cat([h,g],1))
 # Four quadrants, two spatial scales. Before any field head.
 return state,torch.cat([F.avg_pool2d(u,8),F.avg_pool2d(v,4)],1).flatten(2).transpose(1,2)
class Extract:
 def __init__(self,device):
  self.device=device
  self.main=FieldModel('dynamic',device)
  self.depth=FieldModel('depth',device).models
  for m in self.main.models+self.depth:m.to(memory_format=torch.channels_last)
 @torch.inference_mode()
 def get(self,g,t):
  x=build_input(g).to(self.device)
  for q,r in enumerate(encode(self.main.stem,g,t,self.device)):
   h=r.to(self.device).flatten(1);xx=turn(x,q).contiguous(memory_format=torch.channels_last)
   d=[at(m,xx,h) for m in self.main.models+self.depth]
   ctx=torch.cat([a for a,b in d],1)
   loc=torch.cat([b for a,b in d],2).flatten(1)
   out=torch.cat([h,ctx,loc],1)
   assert torch.isfinite(out).all() and out.shape[1]==5888
   yield out.half()
if __name__=='__main__':
 from freeze import P,check,A,write,sha
 import time
 check();z=np.load(P/'canonical_development.npz');t=load_top(z,np.load(P/'topology_development.npz'))
 s=np.load(A/'labels.npz');np.testing.assert_array_equal(s['sample_id'],z['sample_id'])
 for k in ['sample_id','split']:np.testing.assert_array_equal(z[k],np.load(O.parent/'field_teacher_dev/checked.npz')[k])
 mask=s['screen'];gp=z['split_group'][z['split']==1];assert mask.sum()==678 and not set(gp[mask])&set(gp[~mask])
 assert (z['split']==0).sum()==6163 and not set(gp)&set(z['split_group'][z['split']==0])
 np.savez(O/'index.npz',**{k:z[k] for k in ['sample_id','split','split_group','gene','units','physical_sha256']},screen=mask,topology=t)
 model=Extract('cuda');n=len(t);g=z['gene'];start=time.time()
 f=np.lib.format.open_memmap(O/'dev_features.npy','w+',dtype='float16',shape=(8,n,5888))
 original=np.load(O.parent/'field_teacher_dev/latent.npy',mmap_mode='r');err=[]
 for i in range(0,n,128):
  for q,u in enumerate(model.get(g[i:i+128],t[i:i+128])):
   f[q,i:i+len(u)]=u.cpu().numpy()
   err.append(abs(f[q,i:i+len(u),:1280]-original[q,i:i+len(u)].reshape(len(u),-1)).max())
  if i%1024==0:print(i,round(time.time()-start,2),float(max(err)),flush=True)
 f.flush();print('done',time.time()-start, max(err),flush=True)
 write(O/'features.lock',dict(index=sha(O/'index.npz'),features=sha(O/'dev_features.npy'),source=sha(O/'features.py'),old_cache_max_abs=float(max(err))))

