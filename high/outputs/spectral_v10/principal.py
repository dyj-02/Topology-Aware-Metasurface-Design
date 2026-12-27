from tail import *
from calibrate import data_for, regression, nn, F

def transform(values,coef,device):
    x=torch.tensor(values,device=device)
    w=torch.as_tensor(coef,dtype=torch.complex64,device=device)
    # The two diagonal and one off-diagonal moments form a symmetric matrix.
    m=x.flatten(3)
    center=(m*w[None,None,:,:-1]).sum(-1)
    center[:,:2]+=w[None,None,:,-1]
    d=(center[:,0]-center[:,1])*.5
    q=center[:,2]
    angle=.5*torch.atan2(2*(q*d.conj()).real,d.abs().square()-q.abs().square())
    a,b=angle.cos(),angle.sin()
    def rotate(block):
        u,v,c=block.unbind(1)
        avg=(u+v)*.5
        diff=(u-v)*.5
        diag=a[...,None]*diff+b[...,None]*c
        off=a[...,None]*c-b[...,None]*diff
        return torch.stack([avg+diag,avg-diag],1),off
    diag,cross=rotate(m)
    pole,c0=rotate(center[...,None])
    pole=pole/pole.abs().clamp_min(1.)
    offref=(cross*cross.conj()).real.mean(-1,keepdim=True).sqrt().clamp_min(.02)
    coupling=cross/torch.sqrt(offref)
    base=torch.view_as_real(center[:,:2].contiguous())
    delta=diag-pole
    tokens=torch.cat([pole, pole.flip(1), delta,delta.flip(1),
        (coupling**2)[:,None].expand(-1,2,-1,-1),
        (coupling*c0.conj())[:,None].expand(-1,2,-1,-1)],-1)
    return torch.view_as_real(tokens).flatten(3),base,a,b,torch.view_as_real(cross.contiguous())

class Principal(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mu',torch.zeros(13,width))
        self.register_buffer('sd',torch.ones(13,width))
        self.enc=nn.Sequential(nn.Linear(width,144),nn.SiLU(),nn.Dropout(.1),nn.Linear(144,96))
        self.f=nn.Parameter(torch.randn(1,1,13,96)*.15)
        self.exchange=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,96))
        self.pool=nn.Sequential(nn.Conv1d(96,128,3,padding=1),nn.SiLU(),nn.Dropout(.12),nn.Conv1d(128,96,3,padding=1))
        self.readout=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,2+(width-4)//4))
        self.project=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,(width-4)//4))
        self.norm=nn.LayerNorm(96)
    def forward(self,x,base,a,b,cross):
        z=self.enc(((x-self.mu)/self.sd).clamp(-7,7))+self.f
        z=z+.5*self.exchange(torch.cat([z,z.flip(1)],-1))
        h=self.norm(z)
        if self.mode=='frame':
            h=h.mean(1,keepdim=True).expand_as(h)
        else:
            h=torch.cat([h.mean(1,keepdim=True),a[:,None,:,None]*(h[:,0:1]-h[:,1:2])*.5],1)
        mix=self.pool(h.flatten(0,1).transpose(1,2)).transpose(1,2).reshape_as(h)
        if self.mode!='frame':
            oriented=a[:,None,:,None]*mix[:,1:]
            mix=mix[:,:1]+torch.cat([oriented,-oriented],1)
        z=z+mix
        filt=self.readout(z)
        weights=filt[...,2:].reshape(*x.shape[:3],-1,2)
        values=x[...,4:4+filt.shape[-1]-2].reshape_as(weights)
        def apply(v,w):
            r,i=v.unbind(-1)
            pr,pi=w.unbind(-1)
            return torch.stack([(pr*r-pi*i).sum(-1),(pr*i+pi*r).sum(-1)],-1)
        diag=.16*filt[...,:2]+.12*apply(values,weights)
        off=.08*apply(cross,self.project(z.mean(1)).reshape_as(cross))
        diff=(diag[:,0]-diag[:,1])*.5*a[...,None]-off*b[...,None]
        return base+diag.mean(1,keepdim=True)+torch.stack([diff,-diff],1)

def subset(args,idx):
    return [v[idx]for v in args]
@torch.inference_mode()
def infer(model,args):
    model.eval()
    chunks=[model(*subset(args,slice(i,i+256)))for i in range(0,len(args[0]),256)]
    return torch.view_as_complex(torch.cat(chunks).contiguous()).cpu().numpy().astype(complex)

def train(names,mode,args,y,tr,s,coef):
    path=WORK/'nets'/('-'.join(names)+'_'+mode)
    if path.with_suffix('.json').exists():return
    assert not (WORK/'lock.json').exists()
    torch.manual_seed(73)
    start=time.time()
    x=args[0]
    net=Principal(x.shape[-1],mode).cuda()
    net.mu.copy_(x[tr].mean((0,1)))
    net.sd.copy_(x[tr].std((0,1)).clamp_min(.02))
    train=torch.tensor(np.where(tr)[0],device='cuda')
    valid=np.where(~tr)[0]
    sel=valid[s]
    target=torch.view_as_real(torch.tensor(y,dtype=torch.complex64,device='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.025,fused=True)
    epochs=45
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0016,total_steps=epochs,pct_start=.1)
    best=-1.
    hist=[]
    for ep in range(1,epochs+1):
        net.train()
        for batch in train[torch.randperm(len(train),device='cuda')].split(256):
            error=(net(*subset(args,batch))-target[batch]).square().sum(-1)
            loss=(error+.12).pow(.75).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        schedule.step()
        if ep%3==0:
            p=infer(net,subset(args,sel))
            quality=score(y[sel],clip(p))
            hist.append([ep,quality])
            if quality>best:
                best=quality
                epoch=ep
                state={k:v.detach().cpu().clone()for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    p=infer(net,subset(args,valid))
    np.save(path.with_suffix('.npy'),p)
    torch.save(dict(net=state,coef=torch.tensor(coef)),path.with_suffix('.pt'))
    write(path.with_suffix('.json'),dict(tag=path.name,mode=mode,names=names,best=best,epoch=epoch,history=hist,sha=sha(path.with_suffix('.pt')),val=sha(path.with_suffix('.npy'))))
    print(path.name,epoch,best,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    z,tr,s=validate()
    y=truth(z)[:,:,-13:]
    torch.backends.cudnn.deterministic=True
    for key in sys.argv[1:]:
        names=key.split('-')
        values=data_for(names)
        coef=regression(values[tr],y[tr],1.8,True)
        args=transform(values,coef,'cuda')
        for mode in ['frame','aligned']:
            train(names,mode,args,y,tr,s,coef)

