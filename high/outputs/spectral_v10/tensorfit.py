from tail import *
from calibrate import data_for,regression,nn,F
import principal

def encode(values,coef,device):
    x=torch.tensor(values,device=device).flatten(3)
    w=torch.as_tensor(coef,dtype=torch.complex64,device=device)
    center=(x*w[None,None,:,:-1]).sum(-1)
    center[:,:2]+=w[None,None,:,-1]
    base=torch.view_as_real(center[:,:2].contiguous())
    # Decompose each symmetric matrix into its trace and two directional components.
    u,v,c=x.unbind(1)
    main=(u+v)*.5
    axis=(u-v)*.5
    mu=(center[:,0]+center[:,1])*.5
    diff=(center[:,0]-center[:,1])*.5
    off=center[:,2]
    norm=(diff.abs().square()+off.abs().square()).clamp_min(.01).sqrt()
    def center_block(block,ref):
        return torch.cat([ref[...,None],block-ref[...,None]],-1)
    scalar=center_block(main,mu)
    components=torch.stack((center_block(axis,diff),center_block(c,off)),1)
    unit=components[:,:,:,:1]/norm[:,None,:,None]
    dot=(components*unit.conj()).sum(1)
    square=(components*unit).sum(1)
    trace=torch.cat([scalar,dot,square],-1)
    return torch.view_as_real(trace).flatten(2),torch.view_as_real(components).flatten(3),base

class TensorReadout(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mu',torch.zeros(13,3*width))
        self.register_buffer('scale',torch.ones(13,3*width))
        self.register_buffer('sigma',torch.ones(13,width))
        self.proj=nn.Sequential(nn.Linear(3*width,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,96))
        self.vector=nn.Linear(width,64,bias=False)
        self.freq=nn.Parameter(torch.randn(1,13,96)*.15)
        self.fuse=nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Linear(128,96))
        self.norm=nn.LayerNorm(96)
        self.spatial=nn.Sequential(nn.Conv1d(96,128,3,padding=1),nn.SiLU(),nn.Dropout(.12),nn.Conv1d(128,96,3,padding=1))
        self.transport=nn.Conv1d(64,64,3,padding=1,bias=False)
        self.read=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,128),nn.SiLU(),nn.Linear(128,2+2*width+128))
        if mode=='square':
            self.imbalance=nn.Linear(64,96)
            self.rect=nn.Linear(64,64,bias=False)
    def forward(self,trace,components,base):
        w=components.shape[-1]
        h=self.proj(((trace-self.mu)/self.scale).clamp(-6,6))+self.freq
        v=self.vector((components/self.sigma).clamp(-6,6))
        if self.mode=='square':
            h=h+.3*self.imbalance(v[:,0].square()-v[:,1].square())
        g=h+self.fuse(torch.cat([h,torch.log1p(v.square().sum(1))],-1))
        g=g+self.spatial(self.norm(g).transpose(1,2)).transpose(1,2)
        filters=self.read(g)
        def mix(x,f):
            a,b=x[...,::2],x[...,1::2]
            r,i=f[...,::2],f[...,1::2]
            return torch.stack([(a*r-b*i).sum(-1),(a*i+b*r).sum(-1)],-1)
        avg=.15*filters[...,:2]+.095*mix(trace[...,:w],filters[...,2:2+w])
        direction=.10*mix(components[:,0],filters[...,2+w:2+2*w])
        carried=self.transport(v[:,0].transpose(1,2)).transpose(1,2)
        if self.mode=='square':carried=carried+self.rect(v[:,0])
        direction=direction+.02*(carried[...,None]*filters[...,-128:].reshape(len(h),13,64,2)).sum(-2)
        return base+torch.stack([avg+direction,avg-direction],1)

def train(names):
    z,tr,s=validate()
    y=truth(z)[:,:,-13:]
    values=data_for(names)
    coef=regression(values[tr],y[tr],1.8,True)
    args=encode(values,coef,'cuda')
    valid=np.where(~tr)[0]
    sel=valid[s]
    train_ids=torch.tensor(np.flatnonzero(tr),device='cuda')
    target=torch.view_as_real(torch.tensor(y,dtype=torch.complex64,device='cuda'))
    for mode in ['isotropic','square']:
        path=WORK/'nets'/('-'.join(names)+'_'+mode)
        if path.with_suffix('.json').exists():continue
        assert not (WORK/'lock.json').exists()
        start=time.time()
        torch.manual_seed(73)
        torch.backends.cudnn.deterministic=True
        model=TensorReadout(args[1].shape[-1],mode).cuda()
        model.mu.copy_(args[0][tr].mean(0))
        model.scale.copy_(args[0][tr].std(0).clamp_min(.025))
        model.sigma.copy_(args[1][tr].square().mean((0,1)).sqrt().clamp_min(.025))
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.025,fused=True)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0015,total_steps=48,pct_start=.12)
        best=-1.
        hist=[]
        for ep in range(1,49):
            model.train()
            for batch in train_ids[torch.randperm(len(train_ids),device='cuda')].split(256):
                p=model(*principal.subset(args,batch))
                error=(p-target[batch]).square().sum(-1)
                loss=(error+.12).pow(.75).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            sched.step()
            if ep%3==0:
                q=score(y[sel],clip(principal.infer(model,principal.subset(args,sel))))
                hist.append([ep,q])
                if q>best:
                    best=q
                    epoch=ep
                    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(state)
        pred=principal.infer(model,principal.subset(args,valid))
        np.save(path.with_suffix('.npy'),pred)
        torch.save(dict(net=state,coef=torch.tensor(coef)),path.with_suffix('.pt'))
        write(path.with_suffix('.json'),dict(tag=path.name,mode=mode,names=names,best=best,epoch=epoch,history=hist,sha=sha(path.with_suffix('.pt')),val=sha(path.with_suffix('.npy'))))
        print(path.name,epoch,best,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for group in sys.argv[1:]:train(group.split('-'))

