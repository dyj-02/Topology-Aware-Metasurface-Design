from fit import *
# A supervised low frequency irregularity gate and a broadband response stream.
class Joint(nn.Module):
 def __init__(self,n,h):
  super().__init__();self.h=h
  for k,size in [('mu',(33,2)),('sd',(33,2)),('c',(n,)),('s',(n,))]:self.register_buffer(k,torch.zeros(size))
  self.encode=nn.Sequential(nn.Dropout(.08),nn.Linear(n,384),nn.BatchNorm1d(384),nn.SiLU(),nn.Dropout(.18),nn.Linear(384,256),nn.BatchNorm1d(256),nn.SiLU())
  if h:
   self.compress=nn.Sequential(nn.LayerNorm(h),nn.Dropout(.22),nn.Linear(h,256),nn.LayerNorm(256),nn.SiLU())
   self.gate=nn.Sequential(nn.Linear(512,256),nn.Sigmoid())
  self.common=nn.Sequential(nn.Dropout(.16),nn.Linear(256,256),nn.BatchNorm1d(256),nn.SiLU(),nn.Dropout(.15))
  self.base=nn.Linear(256,33*16)
  self.direct=nn.Linear(256,66)
  self.shared=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,2))
  self.prob=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Linear(64,1))
  self.extra=nn.Linear(256,16*2)
 def forward(self,x,h):
  x=self.encode(((x-self.c)/self.s).clamp(-8,8))
  if self.h:
   u=self.compress(h);x=x+self.gate(torch.cat([x,u],1))*u
  a=self.common(x)+x
  v=self.base(a).view(-1,33,16)
  p=(self.shared(v)+.3*self.direct(a).view(-1,33,2)).float()*self.sd+self.mu
  logit=self.prob(x).float().reshape(-1)
  cor=F.pad(self.extra(a).view(-1,16,2).float(),(0,0,0,17))
  return p,logit,cor
def forward(m,x,h,mode):
 p,g,z=m(x,h)
 if mode=='mix':return p+g.sigmoid()[:,None,None]*z,g,p,z
 return p,g,p,z
def extra_features(X,key):
 if key=='none':return None
 if key=='r5':return X[:,:,:1280]
 if key=='both':return torch.cat([X[:,:,:1280],X[:,:,2816:]],2)
 if key=='space':return X[:,:,2816:]
 raise KeyError(key)
@torch.no_grad()
def infer(m,xx,H,mode):
 m.eval();out=[]
 for q in range(8 if H is not None else 2):
  a=xx[:,q%2];h=None if H is None else H[q].float()
  out.append(torch.view_as_complex(forward(m,a,h,mode)[0].contiguous()))
 return torch.stack(out).reshape(-1,2,len(xx),33).mean(0).transpose(0,1).cpu().numpy()
def run(config,z,b,y):
 kind,key,mode,seed=config.split(':');seed=int(seed)
 path=O/('net_'+config.replace(':','_'))
 if path.with_suffix('.json').exists():return
 x=torch.as_tensor(reads(kind),device='cuda')
 H=extra_features(torch.as_tensor(np.load(V/'dev_features.npy',mmap_mode='c'),device='cuda'),key) if key!='none' else None
 tr,va=[np.where(z['split']==k)[0]for k in [0,1]]
 sel=va[b];X=x[sel];hx=H[:,sel]if H is not None else None
 t=torch.view_as_real(torch.as_tensor(y.astype('complex64'),device='cuda'))
 # A supervised label derived only on training rows; neither this label nor any spectrum enters inference.
 lab=torch.zeros(len(y),device='cuda');lab[tr]=torch.tensor((np.mean(abs(y[tr,:,1]-(y[tr,:,0]+y[tr,:,2])*.5),axis=1)>.48).astype('f'),device='cuda')
 torch.manual_seed(seed);m=Joint(x.size(-1),H.size(-1) if H is not None else 0).cuda()
 m.c.copy_(x[tr].mean((0,1)));m.s.copy_(x[tr].std((0,1)).clamp_min(.0001))
 m.mu.copy_(t[tr].mean((0,1)));m.sd.copy_(t[tr].std((0,1)).clamp_min(.045))
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.025,fused=True)
 E=64;sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=E,pct_start=.13)
 hist=[];best=-100;start=time.time()
 tr=torch.tensor(tr,device='cuda')
 for epoch in range(1,E+1):
  m.train()
  for ii in torch.randperm(2*len(tr),device='cuda').split(448):
   id=tr[ii//2];j=ii%2
   q=j+2*torch.randint(4,j.shape,device='cuda')
   yy=t[id,j]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred,g,p,u=forward(m,x[id,j],H[q,id].float() if H is not None else None,mode)
   err=pred-yy
   loss=err.square().mean()+.025*F.smooth_l1_loss(err/m.sd,torch.zeros_like(err))
   if mode=='mix':
    # Labelled training experts. At validation only the geometry-predicted mixture is used.
    loss=loss+.35*(p+lab[id,None,None]*u-yy).square().mean()+.027*F.binary_cross_entropy_with_logits(g,lab[id])
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.5);opt.step()
  sched.step()
  if epoch%4==0:
   p=infer(m,X,hx,mode);a=r2(y[sel],p);hist.append([epoch,a])
   if a>best:
    best=a;bestepoch=epoch
    state={k:q.cpu().clone()for k,q in m.state_dict().items()}
 m.load_state_dict(state);pv=infer(m,x[va],H[:,va]if H is not None else None,mode)
 torch.save(state,path.with_suffix('.pt'));np.save(path.with_suffix('.npy'),pv)
 write(path.with_suffix('.json'),dict(config=config,epoch=bestepoch,score=best,history=hist,sha=sha(path.with_suffix('.pt'))))
 print(config,'screen',round(best,6),'epoch',bestepoch,'seconds',round(time.time()-start,2),flush=True)
if __name__=='__main__':
 z,b=dev();y=truth(z)
 for c in sys.argv[1:]:run(c,z,b,y)

