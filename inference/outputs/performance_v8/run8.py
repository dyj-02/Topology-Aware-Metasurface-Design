import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from operators import *
from descriptors import tokens
from torch import nn
import torch.nn.functional as F
torch.use_deterministic_algorithms(True)
def r2(y,p):return float(1-np.mean(abs(y-p)**2)/np.var(y))
def unpack(x):
 u=x.transpose(0,2,1,3);c=u[:,2];last=np.pad(c[:,:,:-1],((0,0),(0,0),(1,0)))
 cross=np.sqrt(abs(last*c))*np.sign(last*c)
 v=np.stack([u[:,:2],u[:,[1,0]],abs(c[:,None]).repeat(2,1),cross[:,None].repeat(2,1)],3)
 return v
def inputs(k,src):
 if k=='old':return tokens(src)
 if k in ['A','B']:return unpack(src[k]).reshape(len(src[k]),2,8,-1)
 if k=='joint':
  return np.concatenate([unpack(src[t])[:,:,:,:,:128]for t in ['A','B']],2).reshape(len(src['A']),2,16,-1)
 if k=='wide':
  a=np.concatenate([unpack(src[t])[:,:,:,:,:96]for t in ['A','B','dense','edge','multi']],2)
  return a.reshape(len(a),2,30,-1)
 raise ValueError(k)
def keys(k):return ['edge','dense','multi'] if k=='old' else ['A','B','edge','dense','multi'] if k=='wide' else ['A','B'] if k=='joint' else [k]
class Net(nn.Module):
 def __init__(self,n,l,f,aux):
  super().__init__();self.f=f;self.aux=aux
  for name,size in [('mu',(f,2)),('sd',(f,2)),('c',(n,l)),('s',(n,l))]:self.register_buffer(name,torch.zeros(size))
  self.r=nn.Sequential(nn.Dropout(.05),nn.Linear(l,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,64))
  self.id=nn.Parameter(torch.randn(1,n,64)*.1)
  self.proj=nn.Sequential(nn.Linear(n*64,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.22))
  self.ctx=nn.Sequential(nn.Linear(320,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.2))
  self.q=nn.Linear(320,f*32);self.k=nn.Linear(64,32);self.v=nn.Linear(64,32)
  self.b=nn.Parameter(torch.zeros(1,f,n));self.lin=nn.Linear(320,f*2)
  self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
  if aux=='space':
   self.space=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.2),nn.Linear(768,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
   self.lq=nn.Linear(320,64);self.cond=nn.Sequential(nn.Linear(64,320),nn.SiLU())
 def forward(self,x,h=None):
  u=self.r(((x-self.c)/self.s).clamp(-6,6))+self.id
  a=self.proj(u.flatten(1))
  if self.aux=='space':
   loc=self.space(h.view(-1,4,768))
   att=(self.lq(a).unsqueeze(1)@loc.transpose(1,2)*.125).softmax(-1)
   a=a+.60*self.cond((att@loc).squeeze(1))
  z=a+self.ctx(a);q=self.q(z).view(-1,self.f,32)
  w=(self.b+.175*q@self.k(u).transpose(1,2)).softmax(-1)
  out=self.out(torch.cat([q,w@self.v(u)],2))+.18*self.lin(z).view(-1,self.f,2)
  return out.float()*self.sd+self.mu
def net(k,n,l,f,aux):
 if aux in ['none','space']:return Net(n,l,f,aux)
 from advanced import Advanced
 return Advanced(k,n,l,f,aux)
@torch.inference_mode()
def infer(m,x,h):
 m.eval();a=[]
 for j in range(8 if h is not None else 2):
  a.append(torch.cat([m(x[i:i+384,j%2],None if h is None else h[j,i:i+384].float())for i in range(0,len(x),384)]))
 return torch.view_as_complex(torch.stack(a).contiguous()).reshape(-1,2,len(x),m.f).mean(0).transpose(0,1).cpu().numpy()
def fit(tag,z,tr,b,src,truth0,qual):
 k,aux,f,policy,seed=tag.split('_');f=int(f);seed=int(seed)
 root=O/'models'/tag;root.parent.mkdir(exist_ok=True)
 if root.with_suffix('.json').exists():return
 assert not (O/'lock.json').exists()
 x=torch.tensor(inputs(k,src),device='cuda')
 y=truth0[:,:,-f:]
 va=np.where(~tr)[0];sel=va[b];ti=np.where(tr&qual if policy=='pass' else tr)[0]
 t=torch.view_as_real(torch.tensor(y.astype('complex64'),device='cuda'))
 weights=torch.tensor(np.where(qual,1.,.5 if policy=='soft' else 1.).astype('f'),device='cuda')
 H=torch.as_tensor(np.load(D/'dev_features.npy',mmap_mode='c')[:,:,2816:],device='cuda') if aux in ['space','guided'] else None
 torch.manual_seed(seed);m=net(k,*x.shape[2:],f,aux).cuda()
 m.c.copy_(x[ti].mean((0,1)));m.s.copy_(x[ti].std((0,1)).clamp_min(.0001))
 m.mu.copy_(t[ti].mean((0,1)));m.sd.copy_(t[ti].std((0,1)).clamp_min(.04))
 ti=torch.tensor(ti,device='cuda');epochs=45;start=time.time()
 opt=torch.optim.AdamW(m.parameters(),lr=.00185,weight_decay=.018,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00185,total_steps=epochs,pct_start=.15)
 hist=[];best=-1e5
 for ep in range(1,epochs+1):
  m.train()
  ii=torch.randperm(len(ti)*2,device='cuda')
  if policy=='pass':ii=torch.cat([ii,torch.randint(len(ti)*2,(2*int(tr.sum())-len(ii),),device='cuda')])
  for batch in ii.split(416):
   idx=ti[batch//2];pol=batch%2;q=pol+2*torch.randint(4,pol.shape,device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(x[idx,pol],None if H is None else H[q,idx].float())
   e=pred-t[idx,pol];loss=(e.square()+.028*F.smooth_l1_loss(e/m.sd,torch.zeros_like(e),reduction='none')).mean((1,2))
   w=weights[idx];loss=(loss*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  sched.step()
  if ep%3==0:
   p=infer(m,x[sel],None if H is None else H[:,sel])
   full=r2(y[sel],p);high=r2(y[sel,:,-13:],p[:,:,-13:])
   hist.append([ep,full,high])
   if full>best:best=full;epoch=ep;state={key:q.detach().cpu().clone() for key,q in m.state_dict().items()}
 m.load_state_dict(state);p=infer(m,x[va],None if H is None else H[:,va]);assert np.isfinite(p).all()
 torch.save(state,root.with_suffix('.pt'));np.save(root.with_suffix('.npy'),p)
 report=dict(tag=tag,history=hist,seed=seed,ntrain=len(ti),best=best,epoch=epoch,shape=x.shape[2:],sha=sha(root.with_suffix('.pt')),prediction=sha(root.with_suffix('.npy')))
 write(root.with_suffix('.json'),report)
 print(tag,len(ti),epoch,np.round([r2(y[sel],p[b]),r2(y[sel,:,-13:],p[b,:,-13:])],6),round(time.time()-start,2),flush=True)
if __name__=='__main__':
 z,tr,b=dev();base=truth(z);qual=np.load(O/'quality_dev.npy')
 assert sha(O/'quality_dev.npy')==read(O/'plan.json')['quality_dev']
 src={}
 for t in sys.argv[1:]:
  for k in keys(t.split('_')[0]):
   if k not in src:
    path=O if k in ['A','B'] else V
    src[k]=np.load(path/(k+'.npy'),mmap_mode='r')
  fit(t,z,tr,b,src,base,qual)

