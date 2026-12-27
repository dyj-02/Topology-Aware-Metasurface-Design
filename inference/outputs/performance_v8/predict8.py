"""V8 frozen response predictor. Inputs: 20 gene coordinates and 11 deterministic geometry features only."""
from stack8 import *
import bridge as b
from operators import *
from newbasis import extra
from descriptors import generate,multifeature
import argparse,tempfile,subprocess
def valid(g,t):
 g=np.asarray(g,dtype='f');t=np.asarray(t,dtype='f')
 if g.ndim!=2 or not len(g) or g.shape[1]!=20 or t.shape!=(len(g),11) or not np.isfinite(g).all() or not np.isfinite(t).all():raise ValueError('finite gene[N,20] and topology[N,11] required')
 return g,t
def previous(g,t,device):
 with tempfile.TemporaryDirectory()as s:
  f=Path(s)/'geo.npz';out=Path(s)/'previous.npz'
  np.savez(f,gene=g,topology=t)
  subprocess.run([sys.executable,'-B','-X','utf8',str(V/'predict6.py'),str(f),str(out),'--device',device],check=True)
  return np.load(out)['prediction'].astype(complex)
def check():
 lock=read(O/'lock.json')
 for name,h in lock['code'].items():assert sha(O/name)==h,name
 assert sha(V/'decision.json')==lock['prior']
 for k,h in lock['models'].items():assert sha(O/'models'/(k+'.pt'))==h,k
 return lock
@torch.inference_mode()
def predict(g,t,device,parts=False):
 g,t=valid(g,t);l=check()
 ps={'v6':previous(g,t,device)}
 tags=l['models']
 if tags:
  H=None
  if any(k.split('_')[1] in ['space','guided'] for k in tags):
   sys.path.insert(0,str(D))
   from features import Extract
   ex=Extract(device)
   H=torch.cat([torch.stack(list(ex.get(g[i:i+128],t[i:i+128])))[:,:,2816:].contiguous() for i in range(0,len(g),128)],dim=1)
   del ex
  src={}
  for k in sorted(set(a for tag in tags for a in b.keys(tag.split('_')[0]))):
   gen=runblocks if k in ['A','B'] else extra if k in ['C','E'] else generate
   src[k]=multifeature(g,device) if k=='multi' else gen(g,k,device)
  for tag in tags:
   k,aux,f,_,_=tag.split('_');x=torch.tensor(b.inputs(k,src),device=device)
   m=b.r.net(k,*x.shape[2:],int(f),aux)
   m.load_state_dict(torch.load(O/'models'/(tag+'.pt'),map_location='cpu',weights_only=True))
   ps[tag]=b.r.infer(m.to(device),x,H if aux in ['space','guided'] else None).astype(complex)
   del x,m
 ps['raw']=blend(ps,l['mix']) if tags else ps['v6']
 ps['prediction']=clip(ps['raw'])
 if not np.isfinite(ps['prediction']).all():raise ValueError('nonfinite output')
 return ps if parts else ps['prediction']
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('input');a.add_argument('output');a.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
 args=a.parse_args()
 with np.load(args.input,allow_pickle=False)as d:
  if set(d.files)!={'gene','topology'}:raise ValueError('geometry only')
  y=predict(d['gene'],d['topology'],args.device)
 np.savez(args.output,prediction=y,frequency_GHz=np.arange(2.,18.01,.5))

