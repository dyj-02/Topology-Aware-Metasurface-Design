from tail import *
from calibrate import data_for, regression, nn
import principal

def transform(values,coef,gene,device):
    x=torch.tensor(values,device=device)
    w=torch.as_tensor(coef,dtype=torch.complex64,device=device)
    c=(x.flatten(3)*w[None,None,:,:-1]).sum(-1)
    c[:,:2]+=w[None,None,:,-1]
    c=c/c.abs().clamp_min(1.)
    u=x[:,:2]
    v=x[:,2:3]
    cross=c[:,2:3,:,None,None]
    center=c[:,:2,:].unsqueeze(-1).unsqueeze(-1)
    residual=u-center
    # Reflection-even combinations share an embedding across the two channels.
    even=v*cross.conj()
    square=v*v
    amp=u.abs()
    margin=(1-amp.square()-v.abs().square()).clamp(-1,1)
    delta=(u[...,1:9]-u[...,:8]).abs()
    shared=torch.view_as_real(torch.cat([even,square],-1)).flatten(-2).expand(-1,2,-1,-1,-1)
    orient=torch.view_as_real(torch.cat([residual,residual.flip(1)],-1)).flatten(-2)
    x=torch.cat([orient,shared,amp,margin,delta],-1)
    r=torch.as_tensor(gene,dtype=torch.float32,device=device).view(-1,5,2,2)
    d=r[:,:,1]-r[:,:,0]
    n=d.norm(dim=2)
    direction=(d/n.clamp_min(.01).unsqueeze(-1)).square()
    border=((d==0)&(r[:,:,0].abs()==4.5)).float()
    features=torch.stack([direction.sum(1),border.sum(1),direction.square().sum(1),(n>0).float().sum(1)[:,None].expand(-1,2)],-1)
    geometry=torch.cat([features,features.flip(1)],-1)/5
    base=torch.view_as_real(c[:,:2].contiguous())
    return x,base,geometry

class Interpolator(nn.Module):
    def __init__(self,count,width):
        super().__init__()
        self.register_buffer('mu',torch.zeros(13,count,width))
        self.register_buffer('sd',torch.ones(13,count,width))
        self.encoder=nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Linear(96,48))
        self.source=nn.Parameter(torch.randn(count,48)*.1)
        self.freq=nn.Parameter(torch.randn(13,80)*.1)
        self.global_proj=nn.Sequential(nn.Linear(count*48+12,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,80))
        self.context=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,96),nn.SiLU(),nn.Linear(96,80))
        self.temporal=nn.Sequential(nn.Conv1d(80,96,3,padding=1),nn.SiLU(),nn.Dropout(.1),nn.Conv1d(96,80,3,padding=1))
        self.gate=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,24))
        self.output=nn.Sequential(nn.LayerNorm(80),nn.Linear(80,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,base,geometry):
        token=self.encoder(((x-self.mu)/self.sd).clamp(-6,6))+self.source
        extra=geometry[:,:,None,:].expand(-1,-1,13,-1)
        z=self.global_proj(torch.cat([token.flatten(-2),extra,base,base.flip(1)],-1))+self.freq
        z=z+.6*self.context(torch.cat([z,z.flip(1)],-1))
        z=z+self.temporal(z.flatten(0,1).transpose(1,2)).transpose(1,2).reshape_as(z)
        mix=self.gate(torch.cat([z.unsqueeze(-2).expand(-1,-1,-1,token.shape[-2],-1),token],-1))
        a,b=mix[...,0::2],mix[...,1::2]
        r,i=x[...,:24:2],x[...,1:24:2]
        deltas=torch.stack([(a*r-b*i).sum((-1,-2)),(a*i+b*r).sum((-1,-2))],-1)
        return base+.13*deltas+.2*self.output(z)

def train(names):
    z,tr,screen=validate()
    y=truth(z)[:,:,-13:]
    path=WORK/'nets'/('-'.join(names)+'_interpolate')
    if path.with_suffix('.json').exists():return
    assert not (WORK/'lock.json').exists()
    values=data_for(names)
    coef=regression(values[tr],y[tr],1.8,True)
    args=transform(values,coef,z['gene'],'cuda')
    valid=np.where(~tr)[0]
    sel=valid[screen]
    torch.manual_seed(73)
    torch.backends.cudnn.deterministic=True
    model=Interpolator(*args[0].shape[-2:]).cuda()
    model.mu.copy_(args[0][tr].mean((0,1)))
    model.sd.copy_(args[0][tr].std((0,1)).clamp_min(.025))
    train_ids=torch.tensor(np.flatnonzero(tr),device='cuda')
    target=torch.view_as_real(torch.tensor(y,dtype=torch.complex64,device='cuda'))
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.025,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0016,total_steps=42,pct_start=.12)
    best=-1.
    hist=[]
    start=time.time()
    for ep in range(1,43):
        model.train()
        for batch in train_ids[torch.randperm(len(train_ids),device='cuda')].split(256):
            error=(model(*principal.subset(args,batch))-target[batch]).square().sum(-1)
            loss=(error+.10).pow(.75).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        schedule.step()
        if ep%3==0:
            q=score(y[sel],clip(principal.infer(model,principal.subset(args,sel))))
            hist.append([ep,q])
            if q>best:
                best=q
                epoch=ep
                state={k:v.detach().cpu().clone()for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    pred=principal.infer(model,principal.subset(args,valid))
    np.save(path.with_suffix('.npy'),pred)
    torch.save(dict(net=state,coef=torch.tensor(coef)),path.with_suffix('.pt'))
    write(path.with_suffix('.json'),dict(tag=path.name,mode='interpolate',names=names,best=best,epoch=epoch,history=hist,sha=sha(path.with_suffix('.pt')),val=sha(path.with_suffix('.npy'))))
    print(path.name,epoch,best,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:train(k.split('-'))

