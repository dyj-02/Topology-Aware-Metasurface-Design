from learn import *
from edges import generate
from multiscale import multifeature
# Compact multiscale moment representation. Treat geometry operators as a set of tokens.
def tokens(d):
 parts=[]
 for key in ['edge','dense','multi']:
  a=d[key];L=a.shape[-1]
  # Filter geometry moments in order, retaining the signed diagonal and mirror-even cross terms.
  u=a.transpose(0,2,1,3);c=u[:,2];pad=np.pad(c[:,:,:-1],((0,0),(0,0),(1,0)))
  cross=np.sqrt(np.maximum(0,np.abs(pad*c)))*np.sign(c*pad)
  v=np.stack([u[:,:2],u[:,[1,0]],abs(c[:,None]).repeat(2,1),cross[:,None].repeat(2,1)],3)
  # low-order and oscillatory content on a common grid
  j=np.linspace(0,L-1,80);i=j.astype(int);alpha=(j-i).astype('f')
  v=v[...,i]*(1-alpha)+v[...,np.minimum(i+1,L-1)]*alpha
  parts.append(v.reshape(len(a),2,a.shape[1],320))
 return np.concatenate(parts,2).astype('f')
class Bank(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  for k,size in [('mu',(33,2)),('sd',(33,2)),('c',(14,320)),('s',(14,320))]:self.register_buffer(k,torch.zeros(size))
  self.logw=nn.Parameter(torch.zeros(1,33,14))
  self.embed=nn.Sequential(nn.Dropout(.055),nn.Linear(320,112),nn.LayerNorm(112),nn.SiLU(),nn.Dropout(.10),nn.Linear(112,64))
  self.pos=nn.Parameter(torch.randn(1,14,64)*.15)
  self.combine=nn.Sequential(nn.Linear(14*64,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.22))
  if kind!='none':
   self.spatial=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.2),nn.Linear(768,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
   self.localQ=nn.Linear(320,64)
   self.project=nn.Sequential(nn.Linear(64,320),nn.SiLU())
  self.context=nn.Sequential(nn.Linear(320,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.2))
  self.query=nn.Linear(320,33*32)
  self.key=nn.Linear(64,32);self.val=nn.Linear(64,32)
  self.dec=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
  self.skip=nn.Linear(320,66)
 def forward(self,x,h):
  v=self.embed(((x-self.c)/self.s).clamp(-6,6))+self.pos
  a=self.combine(v.flatten(1))
  if self.kind!='none':
   loc=self.spatial(h.view(-1,4,768))
   w=(self.localQ(a).unsqueeze(1)@loc.transpose(1,2)*.125).softmax(2)
   a=a+.6*self.project((w@loc).squeeze(1))
  z=a+self.context(a);q=self.query(z).view(-1,33,32)
  w=(self.logw+.175*q@self.key(v).transpose(1,2)).softmax(-1)
  val=w@self.val(v)
  p=self.dec(torch.cat([q,val],2))+.18*self.skip(z).view(-1,33,2)
  return p.float()*self.sd+self.mu
@torch.no_grad()
def testmodel(m,x,h):
 m.eval();pred=[]
 for q in range(8 if h is not None else 2):
  pred.append(torch.cat([m(x[j:j+384,q%2],h[q,j:j+384].float() if h is not None else None) for j in range(0,len(x),384)]))
 return torch.view_as_complex(torch.stack(pred).contiguous()).view(-1,2,len(x),33).mean(0).transpose(0,1).cpu().numpy()
def runnet(x,y,z,screen,key,seed,override=None):
 name=O/f'bank_{key}_{seed}'
 if name.with_suffix('.json').exists():return
 torch.manual_seed(seed)
 tr,va=[np.where(z['split']==k)[0]for k in [0,1]];sel=va[screen]
 H=override if override is not None else None if key=='none' else torch.as_tensor(np.load(V/'dev_features.npy',mmap_mode='c')[:,:,2816:],device='cuda')
 t=torch.view_as_real(torch.tensor(y.astype('complex64'),device='cuda'))
 m=Bank(key).cuda()
 m.c.copy_(x[tr].mean((0,1)));m.s.copy_(x[tr].std((0,1)).clamp_min(.0001))
 m.mu.copy_(t[tr].mean((0,1)));m.sd.copy_(t[tr].std((0,1)).clamp_min(.04))
 tr=torch.tensor(tr,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.018,fused=True)
 ep=46;sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0018,total_steps=ep,pct_start=.15)
 t0=time.time();log=[];best=-1e5
 for i in range(1,ep+1):
  m.train()
  for ii in torch.randperm(len(tr)*2,device='cuda').split(416):
   id=tr[ii//2];pol=ii%2;q=pol+2*torch.randint(4,pol.shape,device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[id,pol],H[q,id].float() if H is not None else None)
   e=p-t[id,pol]
   loss=e.square().mean()+.028*F.smooth_l1_loss(e/m.sd,torch.zeros_like(e))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
  sched.step()
  if i%3==1 or i==ep:
   p=testmodel(m,x[sel],H[:,sel] if H is not None else None);r=r2(y[sel],p)
   log.append([i,r])
   if r>best:best=r;epoch=i;state={k:q.detach().cpu().clone() for k,q in m.state_dict().items()}
 m.load_state_dict(state);p=testmodel(m,x[va],H[:,va] if H is not None else None)
 torch.save(state,name.with_suffix('.pt'));np.save(name.with_suffix('.npy'),p)
 write(name.with_suffix('.json'),dict(kind=key,seed=seed,epoch=epoch,score=best,history=log,sha=sha(name.with_suffix('.pt'))))
 print(name.name,best,epoch,time.time()-t0,flush=True)
if __name__=='__main__':
 z,b=dev();y=truth(z);x=torch.tensor(tokens({k:np.load(O/(k+'.npy')) for k in ['edge','dense','multi']}),device='cuda')
 for tag in sys.argv[1:]:
  key,s=tag.split(':');runnet(x,y,z,b,key,int(s))


