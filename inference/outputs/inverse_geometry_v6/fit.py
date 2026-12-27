import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from shape import *
from torch import nn
import torch.nn.functional as F
torch.use_deterministic_algorithms(True)
def truth(z):
 return np.stack([10**(z['a_'+k].astype(float)/20)*np.exp(1j*np.deg2rad(z['p_'+k].astype(float))) for k in 'xy'],1)
def r2(y,p):return float(1-np.mean(abs(y-p)**2)/np.var(y.astype(complex)))
def direction(arr):
 # reflection invariant, two exchanged views with the queried port first.
 d=arr.transpose(0,2,1,3)
 p=d[:,2];u=np.sign((p[:,:,:12]*np.arange(1,13)[None,None,:]).sum((1,2))).astype('f')
 return np.stack([np.concatenate([d[:,q],d[:,1-q],p*u[:,None,None]],axis=1).reshape(len(d),-1)for q in range(2)],1)
def shapeinput(vals,kind):
 out=[]
 for a in kind.split('+'):
  if a=='contrast':
   out.append(direction(vals['fine'][:,:,:,:96]-vals['smooth']))
  elif a=='rad':out.append(direction(vals['classic'][:,1:2]))
  else:out.append(direction(vals[a]))
 return np.concatenate(out,-1)
def reads(kind):
 vals={}
 for a in kind.split('+'):
  for k in (['fine','smooth'] if a=='contrast' else ['classic' if a=='rad' else a]):
   if k in vals:continue
   p=O/(k+'.npy');assert sha(p)==read(O/(k+'.lock'))['sha']
   vals[k]=np.load(p)
 return shapeinput(vals,kind)
class Response(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.register_buffer('center',torch.zeros(n));self.register_buffer('scale',torch.ones(n))
  self.register_buffer('mu',torch.zeros(33,2));self.register_buffer('sd',torch.ones(33,2))
  self.proj=nn.Sequential(nn.Linear(n,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.1))
  self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(320,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.16),nn.Linear(320,320),nn.BatchNorm1d(320))for _ in range(3)])
  self.head=nn.Sequential(nn.SiLU(),nn.Linear(320,33*2))
 def forward(self,x):
  x=self.proj((x-self.center)/self.scale)
  for block in self.blocks:x=x+.55*block(x)
  return self.head(x).view(-1,33,2).float()*self.sd+self.mu
def train(geom,y,split,screen,mode,seed):
 prefix=O/f'{mode}_{seed}'
 if prefix.with_suffix('.pt').exists():return
 torch.manual_seed(seed);tr,va=[np.flatnonzero(split==k) for k in (0,1)]
 gpu=lambda a:torch.as_tensor(a,device='cuda')
 x=gpu(geom[tr]).flatten(0,1);t=torch.view_as_real(gpu(y[tr].astype('complex64'))).flatten(0,1);val=gpu(geom[va]).flatten(0,1)
 m=Response(x.shape[1]).cuda()
 m.center.copy_(x.mean(0));m.scale.copy_(x.std(0).clamp_min(.00005))
 m.mu.copy_(t.mean(0));m.sd.copy_(t.std(0).clamp_min(.03))
 opt=torch.optim.AdamW(m.parameters(),lr=.0027,weight_decay=.015,fused=True)
 E=86;sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0027,total_steps=E,pct_start=.12)
 t0=time.time();log=[];snap=[]
 for ep in range(1,E+1):
  m.train();tracker=[]
  for b in torch.randperm(len(x),device='cuda').split(512):
   with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(x[b])
   err=pred-t[b]
   loss=err.square().mean()+.025*F.smooth_l1_loss(err/m.sd,torch.zeros_like(err))
   opt.zero_grad(set_to_none=True);loss.backward();opt.step();tracker.append(loss.detach())
  sched.step()
  if ep in [12,25,40,55,68,74,80,86]:
   with torch.no_grad():
    m.eval();p=torch.view_as_complex(m(val).contiguous()).reshape(-1,2,33).cpu().numpy()
    a=r2(y[va][screen],p[screen]);log.append([ep,float(torch.stack(tracker).mean()),a])
    if ep>=68:snap.append({k:u.clone().cpu() for k,u in m.state_dict().items()})
 avg={k:torch.stack([u[k] for u in snap]).float().mean(0) if snap[0][k].is_floating_point() else snap[-1][k] for k in snap[0]}
 m.load_state_dict(avg);m.eval()
 with torch.inference_mode():p=torch.view_as_complex(m(val).contiguous()).reshape(-1,2,33).cpu().numpy()
 assert np.isfinite(p).all();a=r2(y[va][screen],p[screen]);print(mode,seed,round(a,6),np.round([k[2] for k in log],4),round(time.time()-t0,1),flush=True)
 torch.save(avg,prefix.with_suffix('.pt'));np.save(prefix.with_suffix('.npy'),p)
 write(prefix.with_suffix('.json'),dict(seed=seed,kind=mode,history=log,score=a))
if __name__=='__main__':
 z,b=dev();y=truth(z);ref=np.load(V/'dev.npz');np.testing.assert_allclose(y[z['split']==1],ref['truth'])
 for k in sys.argv[1:]:
  mode,s=k.split(':');train(reads(mode),y,z['split'],b,mode,int(s))

