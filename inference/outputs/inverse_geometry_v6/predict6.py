"""Geometry-only inference. No training set, reference responses, or field records needed."""
from mixture import *
from combine import calibrate
from matched import context
sys.path.insert(0,str(V))
import infer as old
class Predictor6:
 def __init__(self,device=None,audit=False):
  self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
  self.audit=audit
  l=self.lock=read(O/'decision.json')
  for name,h in l['code'].items():
   if name not in ['develop.py','choose.py']:assert sha(O/name)==h,name
  assert sha(V/'decision.json')==l['prior']
  self.prev=old.Fusion(self.device)
  self.nets={}
  self.sets=l['sets'].copy()
  if audit:self.sets['matched']=['bank_matched_'+str(i) for i in [23,311,903]]
  for key,names in self.sets.items():
   for name in names:
    path=O/(name+'.pt');assert sha(path)==l['checkpoints'][path.name]
    state=torch.load(path,map_location='cpu',weights_only=True)
    if name.startswith('bank'):m=Bank(name.split('_')[1])
    elif name.startswith('mixture'):m=Mixture('space')
    else:
     m=Joint(state['c'].numel(),state['compress.0.weight'].numel() if 'compress.0.weight' in state else 0)
    m.load_state_dict(state);self.nets[name]=m.to(self.device).eval()
 @torch.inference_mode()
 def batch(self,g,t,prev):
  dev=self.device
  X=torch.stack(list(self.prev.extract.get(g,t)))
  # Run the locked v5 heads on the identical geometry-only encoder activations.
  for a,ms in self.prev.models.items():
   xx=old.prepare(X,None,a,False)
   prev[a]=torch.stack([old.evaluate(m,xx) for m in ms]).mean(0).cpu().numpy()
  base=sum(np.asarray(w)*prev[k] for k,w in self.prev.w.items() if max(w)>0)
  vals={'edge':generate(g,'edge',dev),'dense':generate(g,'dense',dev),'multi':multifeature(g,dev)}
  if any('smooth' in k for k in self.nets):vals['smooth']=make(g,'smooth',dev)
  features=torch.as_tensor(tokens(vals),device=dev)
  H=X[:,:,2816:];p={'v5':base}
  for a,names in self.sets.items():
   if a=='v5':continue
   out=[]
   for name in names:
    m=self.nets[name]
    if name.startswith('bank'):
     h=None if a=='bank' else context(g,dev) if a=='matched' else H
     y=testmodel(m,features,h)
    elif name.startswith('mixture'):y=mixeval(m,features,H)[0]
    else:
     _,kind,key,mode,seed=name.split('_')
     u=torch.tensor(shapeinput(vals,kind),device=dev)
     y=infer(m,u,extra_features(X,key),mode)
    out.append(y.astype(complex))
   p[a]=np.mean(out,axis=0)
  inputs=np.stack([p[k]for k in self.lock['sets']],-1)
  w=np.asarray(self.lock['fit']['weights'])
  p['raw']=(inputs*w).sum(-1)
  p['pred']=calibrate(inputs,w,self.lock['fit']['cal']) if self.lock['improved'] else base
  return p
 @torch.inference_mode()
 def predict(self,gene,topology):
  g=np.asarray(gene,dtype='f');t=np.asarray(topology,dtype='f')
  if g.ndim!=2 or not len(g) or g.shape[1]!=20 or t.shape!=(len(g),11) or not np.isfinite(g).all() or not np.isfinite(t).all():raise ValueError('Expected finite gene [N,20] and topology [N,11]')
  _,prev=self.prev.old.predict(g,t,parts=True)
  values=[]
  for i in range(0,len(g),128):
   values.append(self.batch(g[i:i+128],t[i:i+128],{k:v[i:i+128]for k,v in prev.items()}))
  res={k:np.concatenate([u[k]for u in values]) for k in values[0]}
  assert np.isfinite(res['pred']).all()
  return res if self.audit else res['pred']
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('input');a.add_argument('output');a.add_argument('--device',default=None)
 args=a.parse_args()
 with np.load(args.input,allow_pickle=False)as d:
  if set(d.files)!={'gene','topology'}:raise ValueError('geometry only')
  p=Predictor6(args.device).predict(d['gene'],d['topology'])
 np.savez(args.output,prediction=p,frequency_GHz=np.arange(2,18.01,.5))

