from filterbank import *
class Mixture(nn.Module):
 def __init__(self,key):
  super().__init__()
  self.key=key
  for k,s in [('mu',(3,33,2)),('sd',(33,2)),('c',(14,320)),('s',(14,320))]:self.register_buffer(k,torch.zeros(s))
  self.enc=nn.Sequential(nn.Dropout(.1),nn.Linear(320,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
  self.proj=nn.Sequential(nn.Linear(14*64,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.18))
  self.cnn=nn.Sequential(nn.LayerNorm(3072),nn.Dropout(.18),nn.Linear(3072,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.15))
  self.side=nn.Sequential(nn.Linear(256,320),nn.SiLU())
  self.meta=nn.Sequential(nn.Linear(576,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,3))
  self.freq=nn.Linear(320,33*24)
  self.orient=nn.Linear(64,24)
  self.head=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,6))
  self.shared=nn.Linear(320,66)
 def forward(self,x,h):
  tok=self.enc(((x-self.c)/self.s).clamp(-6,6))
  a=self.proj(tok.flatten(1));b=self.cnn(h)
  logits=self.meta(torch.cat([a,b],-1)).float()
  f=a+self.side(b)
  q=self.freq(f).view(-1,33,24);k=self.orient(tok)
  z=(q@k.transpose(1,2)*.2).softmax(-1)@k
  r=self.head(torch.cat([q,z],2)).view(-1,33,3,2).transpose(1,2)
  v=self.shared(f).view(-1,1,33,2)
  y=(r.float()+.24*v.float())*self.sd+self.mu
  pred=(logits.softmax(-1)[:,:,None,None]*y).sum(1)
  return pred,y,logits
@torch.no_grad()
def mixeval(m,x,h):
 m.eval();p=[];g=[]
 for q in range(8):
  v,_,logits=m(x[:,q%2],h[q].float())
  p.append(torch.view_as_complex(v.contiguous()));g.append(logits.softmax(-1))
 return (torch.stack(p).reshape(4,2,len(x),33).mean(0).transpose(0,1).cpu().numpy(),torch.stack(g).reshape(4,2,len(x),3).mean(0).transpose(0,1).cpu().numpy())
def main(seed):
 name=O/f'mixture_{seed}';z,b=dev();y=truth(z)
 tr,va=[np.where(z['split']==k)[0] for k in [0,1]];sel=va[b]
 t=torch.view_as_real(torch.tensor(y.astype('complex64'),device='cuda'))
 x=torch.tensor(tokens({k:np.load(O/(k+'.npy')) for k in ['edge','dense','multi']}),device='cuda')
 H=torch.as_tensor(np.load(V/'dev_features.npy',mmap_mode='c')[:,:,2816:],device='cuda')
 labels=torch.zeros(len(x),2,dtype=torch.long,device='cuda')
 dist=abs(y[tr,:,1]-(y[tr,:,0]+y[tr,:,2])/2)
 labels[tr]=torch.as_tensor(np.digitize(dist,[.45,1.46]),device='cuda')
 torch.manual_seed(seed);m=Mixture('space').cuda()
 m.c.copy_(x[tr].mean((0,1)));m.s.copy_(x[tr].std((0,1)).clamp_min(.0001))
 m.sd.copy_(t[tr].std((0,1)).clamp_min(.04))
 for k in range(3):m.mu[k].copy_(t[tr][labels[tr]==k].mean(0))
 opt=torch.optim.AdamW(m.parameters(),lr=.0019,weight_decay=.02,fused=True)
 tr=torch.tensor(tr,device='cuda');E=48;sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0019,total_steps=E,pct_start=.15)
 hist=[];best=-1e5;start=time.time()
 for ep in range(1,E+1):
  m.train()
  for ii in torch.randperm(2*len(tr),device='cuda').split(416):
   id=tr[ii//2];pol=ii%2;q=pol+2*torch.randint(4,pol.shape,device='cuda')
   c=labels[id,pol];target=t[id,pol]
   with torch.autocast('cuda',dtype=torch.bfloat16):p,u,l=m(x[id,pol],H[q,id].float())
   teacher=u[torch.arange(len(c),device='cuda'),c]
   e=p-target
   loss=e.square().mean()+.4*(teacher-target).square().mean()+.033*F.cross_entropy(l,c)+.02*F.smooth_l1_loss(e/m.sd,torch.zeros_like(e))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  sched.step()
  if ep%3==0:
   p,_=mixeval(m,x[sel],H[:,sel]);a=r2(y[sel],p);hist.append([ep,a])
   if a>best:best=a;epoch=ep;state={k:t0.detach().cpu().clone() for k,t0 in m.state_dict().items()}
 m.load_state_dict(state);p,prob=mixeval(m,x[va],H[:,va])
 torch.save(state,name.with_suffix('.pt'));np.save(name.with_suffix('.npy'),p);np.save(O/f'prob_{seed}.npy',prob)
 write(name.with_suffix('.json'),dict(seed=seed,epoch=epoch,score=best,history=hist,sha=sha(name.with_suffix('.pt'))))
 print(name.name,epoch,best,time.time()-start,flush=True)
if __name__=='__main__':
 for seed in sys.argv[1:]:main(int(seed))

