from geometry11 import *
import torch.nn as nn
import torch.nn.functional as F
from stack8 import search

# Projection of the two diagonal directions and reflection-even off-diagonal terms.
def regress(features,targets):
    d=features[:,:2].reshape(-1,20,features.shape[-1]).transpose(1,0,2).astype(complex)
    a=np.concatenate([d,np.ones_like(d[:,:,:1])],2)
    b=targets.reshape(-1,20).T[:,:,None]
    h=a.conj().transpose(0,2,1)
    return np.linalg.solve(h@a+.8*np.eye(a.shape[-1]),h@b)[:,:,0]

def transform(features,coeff,device):
    vals=torch.tensor(features,device=device)
    w=torch.as_tensor(coeff,device=device,dtype=torch.complex64)
    center=(vals*w[None,None,:,:-1]).sum(-1)
    center[:,:2]+=w[None,None,:,-1]
    center=center/center.abs().clamp_min(1.)
    u=vals[:,:2]
    off=vals[:,2:3]
    ref=center[:,2:3,:,None]
    diff=u-center[:,:2,:,None]
    shared=torch.cat([off*ref.conj(),off*ref],-1).expand(-1,2,-1,-1)
    diagonal=center[:,:2]
    base=torch.view_as_real(diagonal.contiguous())
    tokens=torch.cat([diff,diff.flip(1),shared,diagonal[...,None],diagonal.flip(1)[...,None]],-1)
    return torch.view_as_real(tokens).flatten(3),base

class Calibrator(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mu',torch.zeros(20,width))
        self.register_buffer('sd',torch.ones(20,width))
        self.token=nn.Sequential(nn.Linear(width,144),nn.SiLU(),nn.Dropout(.08),nn.Linear(144,96))
        self.shift=nn.Parameter(.15*torch.randn(1,1,20,96))
        self.interaction=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,96))
        self.linear=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,80),nn.SiLU(),nn.Linear(80,2+(width-4)//4))
        self.normal=nn.LayerNorm(96)
        self.local=nn.Sequential(nn.Conv1d(96,128,3,padding=1),nn.SiLU(),nn.Dropout(.10),nn.Conv1d(128,96,3,padding=1))
        if mode=='interleaved':
            self.same=nn.Sequential(nn.Conv1d(96,96,3,dilation=2,padding=2),nn.SiLU(),nn.Conv1d(96,96,3,dilation=2,padding=2))
        elif mode=='global':
            self.pool=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,96))
        elif mode=='attention':
            self.attn=nn.MultiheadAttention(96,4,dropout=.10,batch_first=True)
    def forward(self,x,base):
        z=self.token(((x-self.mu)/self.sd).clamp(-8,8))+self.shift
        u=z+.6*self.interaction(torch.cat([z,z.flip(1)],-1))
        h=self.normal(u).flatten(0,1)
        seq=h.transpose(1,2)
        filtered=self.local(seq).transpose(1,2)
        if self.mode=='interleaved':
            filtered=filtered+self.same(seq).transpose(1,2)
        elif self.mode=='attention':
            filtered=filtered+self.attn(h,h,h,need_weights=False)[0]
        elif self.mode=='global':
            center=u.mean(2,keepdim=True)
            u=u+.65*self.pool(torch.cat([center,center.flip(1)],-1))
        weights=self.linear(u+filtered.reshape_as(u))
        count=(weights.shape[-1]-2)//2
        a,b=weights[...,2::2],weights[...,3::2]
        re,im=x[...,:count*2:2],x[...,1:count*2:2]
        update=torch.stack([(a*re-b*im).sum(-1),(a*im+b*re).sum(-1)],-1)
        return base+.18*weights[...,:2]+.09*update

@torch.inference_mode()
def infer(net,x,base):
    net.eval()
    values=torch.cat([net(x[i:i+256],base[i:i+256])for i in range(0,len(x),256)])
    return torch.view_as_complex(values.contiguous()).cpu().numpy().astype(complex)

def fit(names,mode,params,x,base,tr,s,y):
    root=W/'models'/('-'.join(names)+'_'+mode)
    if root.with_suffix('.json').is_file():return
    assert not (W/'lock.json').exists()
    dev=x.device
    idx=torch.tensor(np.flatnonzero(tr),device=dev)
    valid=np.flatnonzero(~tr)
    selection=valid[s]
    label=torch.view_as_real(torch.as_tensor(y.astype('complex64'),device=dev))
    torch.manual_seed(73)
    torch.backends.cudnn.deterministic=True
    model=Calibrator(x.shape[-1],mode).to(dev)
    model.mu.copy_(x[tr].mean((0,1)))
    model.sd.copy_(x[tr].std((0,1)).clamp_min(.015))
    opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.02,fused=True)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0017,total_steps=48,pct_start=.12)
    best=-1
    history=[]
    start=time.time()
    for ep in range(1,49):
        model.train()
        for batch in idx[torch.randperm(len(idx),device=dev)].split(256):
            pred=model(x[batch],base[batch])
            e=(pred-label[batch]).square().sum(-1)
            loss=e.mean() if mode=='interleaved' else (e+.12).pow(.75).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        scheduler.step()
        if ep%3==0:
            p=infer(model,x[selection],base[selection])
            val=score(y[selection],clip(p))
            history.append([ep,val])
            if val>best:
                best=val
                epoch=ep
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    p=infer(model,x[valid],base[valid])
    assert np.isfinite(p).all()
    torch.save(dict(net=state,coef=torch.tensor(params)),root.with_suffix('.pt'))
    np.save(root.with_suffix('.npy'),p)
    write(root.with_suffix('.json'),dict(names=names,mode=mode,history=history,best=best,epoch=epoch,
          net=sha(root.with_suffix('.pt')),pred=sha(root.with_suffix('.npy'))))
    print(root.name,epoch,best,round(time.time()-start,1),flush=True)

def load(names):
    blocks=[]
    for k in names:
        path=W/(k+'.npy')
        assert sha(path)==read(path.with_suffix('.json'))['sha']
        blocks.append(np.load(path))
    return np.concatenate(blocks,-1)
def train(groups):
    (W/'models').mkdir(exist_ok=True)
    z,tr,s,y,old=development()
    for group in groups:
        names=group.split('-')
        values=load(names)
        coef=regress(values[tr],y[tr,:,:20])
        x,base=transform(values,coef,'cuda')
        for mode in ['global','interleaved','attention']:
            fit(names,mode,coef,x,base,tr,s,y[:,:,:20])
        del x,base
if __name__=='__main__':train(sys.argv[1:])

