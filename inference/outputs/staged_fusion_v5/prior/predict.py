"""Response-only inference on the original 33-point grid. No data lookup."""
from model import Model,inputs,lattice,turn
from geometry import Encoder,encode
from attention_model import RegionNet
from direct_model import Direct,descriptors
import torch,numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent
class Predictor:
 def __init__(self,device=None):
  self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
  self.settings=json.loads((O/'inference.json').read_text(encoding='utf8'))
  self.heads={}
  for group,model in [('surface',Model),('height',Model),('region',RegionNet),('direct',Direct)]:
   if group not in self.settings['weights']:continue
   states=torch.load(O/(group+'.pt'),weights_only=True,map_location='cpu')
   self.heads[group]=[]
   for state in states:
    m=model();m.load_state_dict(state,strict=True)
    self.heads[group].append(m.to(self.device).eval())
  self.backbones=[]
  if set(self.heads)-{'direct'}:
   cp=torch.load(O/'encoders.pt',weights_only=True,map_location='cpu')
   assert cp['topology']==self.settings['topology']
   for s in cp['states']:
    m=Encoder(len(s['mu']));m.load_state_dict(s,strict=True)
    self.backbones.append(m.to(self.device).eval())
 @torch.inference_mode()
 def predict(self,gene,topology,frequencies=None,parts=False):
  g=np.asarray(gene,dtype='f');t=np.asarray(topology,dtype='f')
  if not (len(g)>0 and g.shape==(len(g),20) and t.shape==(len(g),11) and np.isfinite(g).all() and np.isfinite(t).all()):
   raise ValueError('Required finite arrays: gene [N,20], topology [N,11]')
  grid=np.arange(2.,18.01,.5);f=grid if frequencies is None else np.atleast_1d(frequencies)
  if not np.isin(f,grid).all():raise ValueError('Expected a subset of 2:0.5:18 GHz')
  ii=np.searchsorted(grid,f)
  out={k:[]for k in self.heads}
  for start in range(0,len(g),384):
   a=g[start:start+384];b=t[start:start+384]
   ras=inputs(a).to(self.device);views={k:[] for k in self.heads}
   latent=encode(self.backbones,a,b,self.device) if self.backbones else [None]*8
   for q,x in enumerate(latent):
    patches=lattice(turn(ras,q))
    if x is not None:x=x.to(self.device)
    for key,models in self.heads.items():
     inp=torch.tensor(descriptors(a,b,q),device=self.device) if key=='direct' else x
     avg=[]
     for m in models:avg.append(torch.cat([m(inp[j:j+160],patches[j:j+160]) for j in range(0,len(a),160)]))
     p=torch.view_as_complex(torch.stack(avg).mean(0).contiguous())
     views[key].append(p.flip(1) if q%2 else p)
   for key in views:out[key].append(torch.stack(views[key]).mean(0).cpu().numpy()[:,:,ii])
  predictions={k:np.concatenate(v)for k,v in out.items()}
  result=sum(val*self.settings['weights'][k] for k,val in predictions.items())
  return (result,predictions) if parts else result
def predict(gene,topology,frequencies=None,device=None):
 return Predictor(device).predict(gene,topology,frequencies)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('input');parser.add_argument('output');parser.add_argument('--device',default=None)
 args=parser.parse_args();torch.set_num_threads(3)
 with np.load(args.input,allow_pickle=False) as d:
  if set(d.files)!={'gene','topology'}:raise ValueError('Expected exactly gene and topology')
  y=predict(d['gene'],d['topology'],device=args.device)
 np.savez(args.output,frequency_GHz=np.arange(2.,18.01,.5),prediction=y)
