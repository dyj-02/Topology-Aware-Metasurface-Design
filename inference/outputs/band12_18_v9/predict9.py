from train9 import *
from choose9 import apply
from predict8 import previous,valid,check,generate,multifeature,runblocks,extra,clip
import argparse
def verify():
 l=read(H/'lock.json')
 assert sha(O/'lock.json')==l['prior']
 for k,h in l['code'].items():assert sha(H/k)==h
 check()
 return l
@torch.inference_mode()
def parts(g,t,names,device):
 sys.path.insert(0,str(D))
 from features import Extract
 ex=Extract(device)
 spatial=torch.cat([torch.stack(list(ex.get(g[i:i+128],t[i:i+128])))[:,:,2816:].contiguous()for i in range(0,len(g),128)],dim=1)
 del ex
 src={};ps={}
 for k in sorted(set(a for tag in names for a in b.keys(tag.removeprefix('matched_').split('_')[0]))):
  gen=runblocks if k in ['A','B']else extra if k in ['C','E']else generate
  src[k]=multifeature(g,device)if k=='multi'else gen(g,k,device)
 for tag in names:
  k,aux,f,_,_=tag.removeprefix('matched_').split('_')
  x=torch.tensor(b.inputs(k,src),device=device)
  net=b.r.net(k,*x.shape[2:],int(f),aux)
  path=(H if tag in new or tag.startswith('matched_') else O)/'models'/(tag.removeprefix('matched_')+'.pt')
  if tag in new or tag.startswith('matched_'):assert sha(path)==read(H/'lock.json')['models'][tag]
  net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
  ps[tag]=b.r.infer(net.to(device),x,spatial if aux in ['guided','space']else None).astype(complex)[:,:,-13:]
  del net,x
 return ps
def predict(g,t,device,pure=False):
 g,t=valid(g,t);l=verify()
 mode=l['pure'] if pure else l['pick']
 m=l['options'][mode]if mode!='V8'else read(O/'lock.json')['mix']['hi']
 ps={}
 if 'v6' in m['names']:ps['v6']=previous(g,t,device)[:,:,-13:]
 ps.update(parts(g,t,[k for k in m['names']if k!='v6'],device))
 out=apply(ps,m)
 assert out.shape==(len(g),2,13) and np.isfinite(out).all()
 return out
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('input');a.add_argument('output');a.add_argument('--device',default='cuda'if torch.cuda.is_available()else 'cpu');a.add_argument('--pure',action='store_true')
 args=a.parse_args()
 with np.load(args.input,allow_pickle=False)as z:
  if set(z.files)!={'gene','topology'}:raise ValueError('geometry only')
  y=predict(z['gene'],z['topology'],args.device,args.pure)
 np.savez(args.output,prediction=y,frequency_GHz=np.arange(12.,18.01,.5))

