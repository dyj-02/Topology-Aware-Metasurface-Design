from project import *
import torch.nn as nn
import torch.nn.functional as F

def contract(name,data,offsets,blur):
    v=smooth_features(name,data,offsets,blur)
    # Match the two axes to the stored channel order established on training rows.
    x,y,c=v[:,1],v[:,0],v[:,2]
    return np.stack([x,y,c],axis=1).astype(np.complex64)

def token(name,data):
    a=contract(name,data,[-.024,-.012,-.006,-.003,0,.003,.006,.012,.024],.001)
    b=contract(name,data,[-.012,0,.012],.012)
    return np.concatenate([a,b],-1)

def tokens(names,data,device):
    values=np.stack([token(k,data[k])for k in names],3)
    x=torch.tensor(values,device=device)
    u=x[:,:2]
    cross=x[:,2]
    even=cross**2
    relative=cross*cross[:,:,:,4:5].conj()
    shared=torch.cat([even,relative],-1)[:,None].expand(-1,2,-1,-1,-1)
    raw=torch.cat([u,u.flip(1),shared],-1)
    feats=torch.view_as_real(raw).flatten(3)
    return feats,torch.view_as_real(u[:,:,:,:,4].mean(-1))

class LocalReadout(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mu',torch.zeros(13,width))
        self.register_buffer('sd',torch.ones(13,width))
        self.encode=nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,96))
        self.frequency=nn.Parameter(torch.randn(1,13,96)*.2)
        self.norm=nn.LayerNorm(96)
        if mode=='conv':
            self.mix=nn.Sequential(nn.Conv1d(96,96,3,padding=1),nn.SiLU(),nn.Dropout(.12),nn.Conv1d(96,96,3,padding=1))
        elif mode=='attention':
            self.att=nn.MultiheadAttention(96,4,dropout=.1,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,base):
        z=self.encode(((x-self.mu)/self.sd).clamp(-6,6))+self.frequency
        a=self.norm(z)
        if self.mode=='conv':
            z=z+self.mix(a.transpose(1,2)).transpose(1,2)
        if self.mode=='attention':
            z=z+self.att(a,a,a,need_weights=False)[0]
        return base+.5*self.head(z)

@torch.inference_mode()
def predict(net,x,base):
    net.eval()
    pred=net(x.flatten(0,1),base.flatten(0,1)).view(len(x),2,13,2)
    return torch.view_as_complex(pred.contiguous()).cpu().numpy().astype(complex)

def train(names,mode,x,base,y,tr,screen):
    tag='-'.join(names)+'_'+mode
    path=WORK/'nets'/tag
    if path.with_suffix('.json').exists():return
    assert not (WORK/'lock.json').exists()
    device=x.device
    torch.manual_seed(73)
    net=LocalReadout(x.shape[-1],mode).to(device)
    net.mu.copy_(x[tr].mean((0,1)))
    net.sd.copy_(x[tr].std((0,1)).clamp_min(.015))
    idx=torch.as_tensor(np.where(tr)[0],device=device)
    sel=np.where(~tr)[0][screen]
    label=torch.view_as_real(torch.tensor(y.astype('complex64'),device=device))
    inputs=x[sel],base[sel]
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02,fused=True)
    epochs=38
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=epochs,pct_start=.12)
    best=-10
    hist=[]
    start=time.time()
    for ep in range(1,epochs+1):
        net.train()
        for j in torch.randperm(len(idx)*2,device=device).split(512):
            i=idx[j//2]
            k=j%2
            out=net(x[i,k],base[i,k])
            loss=F.mse_loss(out,label[i,k])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        scheduler.step()
        if ep%2==0:
            s=score(y[sel],clip(predict(net,*inputs)))
            hist.append([ep,s])
            if s>best:
                best=s
                state={k:v.detach().cpu().clone()for k,v in net.state_dict().items()}
                epoch=ep
    net.load_state_dict(state)
    pred=predict(net,x[~tr],base[~tr])
    torch.save(state,path.with_suffix('.pt'))
    np.save(path.with_suffix('.npy'),pred)
    write(path.with_suffix('.json'),dict(tag=tag,mode=mode,names=names,best=best,epoch=epoch,history=hist,sha=sha(path.with_suffix('.pt')),val=sha(path.with_suffix('.npy'))))
    print(tag,epoch,best,round(time.time()-start,1),flush=True)

def load(names):
    src={}
    for k in names:
        path=WORK/(k+'.npy')
        assert sha(path)==read(path.with_suffix('.json'))['sha']
        src[k]=np.load(path,mmap_mode='r')
    return src
if __name__=='__main__':
    z,tr,s=validate()
    (WORK/'nets').mkdir(exist_ok=True)
    y=truth(z)[:,:,-13:]
    torch.backends.cudnn.deterministic=True
    for key in sys.argv[1:]:
        names=key.split('-')
        x,base=tokens(names,load(names),'cuda')
        print('shape',x.shape,flush=True)
        for mode in ['local','conv','attention']:
            train(names,mode,x,base,y,tr,s)
        del x,base

