"""Geometry-only multi-task predictors, including frequency-dependent descriptors. No database loading."""
from pathlib import Path
import numpy as np,torch,json
from geometry import Encoder,encode
from dynamic_model import Dynamic
from engine import Spatial,turn,unturn,build_input
from search import concentration
O=Path(__file__).resolve().parent
class FieldModel:
 def __init__(self,role='depth',device=None):
  if role not in ['depth','dynamic','aligned']:raise ValueError('Choose depth, dynamic, or aligned')
  torch.backends.cudnn.allow_tf32=False
  torch.backends.cuda.matmul.allow_tf32=False
  self.role=role;self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
  self.stats=dict(np.load(O/'normalization.npz',allow_pickle=False))
  self.models=[]
  for seed in [73,311,903]:
   m=Spatial() if role=='aligned' else Dynamic()
   m.load_state_dict(torch.load(O/f'{role}_{seed}.pt',map_location='cpu',weights_only=True)['model'])
   self.models.append(m.to(self.device).eval())
  self.stem=[]
  if role!='aligned':
   ck=torch.load(O/'encoders.pt',map_location='cpu',weights_only=True)
   assert ck['topology']==json.loads((O/'topology.json').read_text(encoding='utf-8-sig'))
   for state in ck['states']:
    module=Encoder(len(state['mu']));module.load_state_dict(state);self.stem.append(module.to(self.device).eval())
 @torch.inference_mode()
 def batch(self,g,t):
  x=build_input(g).to(self.device)
  latent=encode(self.stem,g,t,self.device)if self.stem else [None]*8
  out=[];s=[]
  for q,h in enumerate(latent):
   a=turn(x,q);fields=[];scalars=[]
   for m in self.models:
    p=m(a,h.flatten(1).to(self.device))if self.stem else m(a)
    fields.append(unturn(p[0],q));scalars.append(p[1])
   out.append(torch.stack(fields).mean(0));s.append(torch.stack(scalars).mean(0))
  return torch.stack(out).mean(0).cpu().numpy(),torch.stack(s).mean(0).cpu().numpy()
 def predict(self,gene,topology=None,normalized=False):
  g=np.asarray(gene,dtype='f');t=None if topology is None else np.asarray(topology,dtype='f')
  if g.ndim!=2 or g.shape[1]!=20 or not len(g) or not np.isfinite(g).all():raise ValueError('gene must be a finite N by 20 array')
  if self.stem and (t is None or t.shape!=(len(g),11) or not np.isfinite(t).all()):raise ValueError('topology must follow topology.json')
  ans=[self.batch(g[j:j+64],None if t is None else t[j:j+64])for j in range(0,len(g),64)]
  v=np.concatenate([x[0]for x in ans]);u=np.concatenate([x[1]for x in ans])
  if normalized:return dict(maps=v,scalars=u)
  z=self.stats;v=v*z['scale']+z['center'];u=np.exp(u*z['gscale']+z['gcenter'])-.0001
  # Output normalized descriptors only. No physical amplitude or phase reference is asserted.
  s=v[:,0];adj=u[:,:32];f=np.arange(2.,18.01,.5)
  return dict(frequency_GHz=f,centered_log_intensity=s,relative_inphase=v[:,1],relative_quadrature=v[:,2],centered_log_nonuniform=v[:,3],change=adj,contrast=u[:,32:],change_top3_start_GHz=f[np.argsort(-adj,1)[:,:3]],concentration=concentration(s))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--role',choices=['aligned','dynamic','depth'],default='depth');p.add_argument('--device',default=None);a=p.parse_args()
 torch.set_num_threads(3)
 with np.load(a.input,allow_pickle=False) as z:
  if set(z.files)not in ({'gene'},{'gene','topology'}):raise ValueError('Geometry inputs only')
  pred=FieldModel(a.role,a.device).predict(z['gene'],z['topology']if 'topology'in z else None)
 np.savez(a.output,**pred)


