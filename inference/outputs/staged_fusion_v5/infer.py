"""Predict stored complex responses from geometry only. No training or field files are opened."""
from paths import *
sys.path.insert(0,str(O/'prior'))
from predict import Predictor
import hashlib
def verify(name,h):
 with open(O/name,'rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=h:raise RuntimeError('changed file '+name)
class Fusion:
 def __init__(self,device=None,audit=False):
  self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
  self.audit=audit
  self.lock=json.loads((O/'decision.json').read_text(encoding='utf8'))
  self.w=self.lock['weights']
  for name in ['features.py','paths.py','model.py','infer.py']:verify(name,self.lock['code'][name])
  verify('stage1.sha256.json',self.lock['stage1'])
  for a,h in json.loads((O/'stage1.sha256.json').read_text(encoding='utf8')).items():
   if a.startswith('model/') and not a.startswith('model/aligned_') and 'example' not in a:verify('stage1/'+a,h)
  for a,h in self.lock['prior'].items():verify('prior/'+a,h)
  self.old=Predictor(self.device)
  self.models={}
  for arm in arms:
   if not audit and (not self.lock['confirmed'] or max(self.w[arm])==0):continue
   for a in [arm,arm+'_ctrl'] if audit else [arm]:
    self.models[a]=[]
    for seed in seeds:
     name=f'{a}_{seed}.pt';verify('weights/'+name,self.lock['models'][name])
     m=Net(arm);m.load_state_dict(torch.load(O/'weights'/name,map_location='cpu',weights_only=True))
     self.models[a].append(m.to(self.device).eval())
  if self.models:self.extract=Extract(self.device)
 @torch.inference_mode()
 def predict(self,gene,topology):
  g=np.asarray(gene,dtype='f');t=np.asarray(topology,dtype='f')
  if g.ndim!=2 or len(g)<1 or g.shape[1]!=20 or t.shape!=(len(g),11) or not np.isfinite(g).all() or not np.isfinite(t).all():raise ValueError('Expected finite gene [N,20] and topology [N,11]')
  orig,p=self.old.predict(g,t,parts=True);p['baseline']=orig
  chunks={a:[] for a in self.models}
  for i in range(0,len(g),128):
   if not self.models:break
   u=g[i:i+128];X=torch.stack(list(self.extract.get(u,t[i:i+128])))
   r=patches(u,self.device) if self.audit else None
   for a,ms in self.models.items():
    x=prepare(X,r,a.split('_')[0],a.endswith('_ctrl'))
    chunks[a].append(torch.stack([evaluate(m,x) for m in ms]).mean(0).cpu().numpy())
  p.update({a:np.concatenate(v) for a,v in chunks.items()})
  def mix(ctrl):
   return sum(np.asarray(w)*p[k+'_ctrl' if ctrl and k in arms else k] for k,w in self.w.items() if max(w)>0)
  if self.audit:
   p['candidate']=mix(False);p['matched_control']=mix(True)
  p['chosen']=mix(False) if self.lock['confirmed'] else orig
  return p if self.audit else p['chosen']
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('input');a.add_argument('output');a.add_argument('--device',default=None);args=a.parse_args()
 with np.load(args.input,allow_pickle=False)as d:
  if set(d.files)!={'gene','topology'}:raise ValueError('Geometry only')
  pr=Fusion(args.device).predict(d['gene'],d['topology'])
 np.savez(args.output,prediction=pr,frequency_GHz=np.arange(2,18.1,.5))

