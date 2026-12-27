from tail import *
from calibrate import data_for, regression, arguments, nn, F

class AdaptivePair(nn.Module):
    """Share both directions and jointly refine the 13 predictions with learned local filters."""
    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer('mean', torch.zeros(13,width))
        self.register_buffer('scale', torch.ones(13,width))
        self.project = nn.Sequential(nn.Linear(width,128), nn.SiLU(), nn.Linear(128,96))
        self.position = nn.Parameter(.1*torch.randn(1,1,13,96))
        self.context = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,96))
        self.spectral = nn.Sequential(nn.Conv1d(96,128,3,padding=1),nn.SiLU(),nn.Dropout(.1),nn.Conv1d(128,96,3,padding=1))
        self.norm = nn.LayerNorm(96)
        if mode=='spatial':
            self.local = nn.Sequential(nn.LayerNorm(768),nn.Dropout(.25),nn.Linear(768,96),nn.SiLU(),nn.Linear(96,96))
            self.query = nn.Linear(96,96)
        if mode=='global':
            self.global_pool = nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,96))
        self.factors = nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,(width-6)//4+2))
    def forward(self,x,base,latent=None):
        u=self.project(((x-self.mean)/self.scale).clamp(-6,6))+self.position
        z=u+.6*self.context(torch.cat([u,u.flip(1)],-1))
        if self.mode=='spatial':
            features=self.local(latent.view(len(x),2,4,768))
            att=(self.query(z)@features.transpose(-2,-1)*.102).softmax(-1)
            z=z+.5*(att@features)
        if self.mode=='global':
            avg=z.mean(2,keepdim=True)
            z=z+.6*self.global_pool(torch.cat([avg,avg.flip(1)],-1))
        seq=self.norm(z).flatten(0,1).transpose(1,2)
        z=z+self.spectral(seq).transpose(1,2).reshape_as(z)
        w=self.factors(z)
        shape=(*x.shape[:3],-1,2)
        a,b=w[...,2:].reshape(shape).unbind(-1)
        r,i=x[...,6:4+w.shape[-1]].reshape(shape).unbind(-1)
        residual=torch.stack([(a*r-b*i).sum(-1),(a*i+b*r).sum(-1)],-1)
        return base+.18*w[...,:2]+.12*residual

@torch.inference_mode()
def predict(model,x,base,h=None):
    model.eval()
    values=[]
    for j in range(4 if h is not None else 1):
        latent=None if h is None else h[j].float()
        pieces=[]
        for start in range(0,len(x),256):
            portion=slice(start,start+256)
            pieces.append(model(x[portion],base[portion],None if latent is None else latent[portion]))
        values.append(torch.view_as_complex(torch.cat(pieces).contiguous()))
    return torch.stack(values).mean(0).cpu().numpy().astype(complex)

def reshape_h(activations):
    return activations.reshape(4,2,-1,3072).transpose(1,2)

def fit_pair(names,mode,x,base,coef,y,tr,s,latent):
    path=WORK/'nets'/('-'.join(names)+'_'+mode)
    if path.with_suffix('.json').exists():return
    assert not (WORK/'lock.json').exists()
    torch.manual_seed(73)
    device=x.device
    model=AdaptivePair(x.shape[-1],mode).to(device)
    model.mean.copy_(x[tr].mean((0,1)))
    model.scale.copy_(x[tr].std((0,1)).clamp_min(.02))
    train=torch.tensor(np.flatnonzero(tr),device=device)
    valid=np.flatnonzero(~tr)
    select=valid[s]
    t=torch.view_as_real(torch.tensor(y.astype('complex64'),device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.03,fused=True)
    epochs=45
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0018,total_steps=epochs,pct_start=.12)
    history=[]
    best=-1.
    start=time.time()
    for ep in range(1,epochs+1):
        model.train()
        for batch in train[torch.randperm(len(train),device=device)].split(256):
            context=None
            if latent is not None:
                view=torch.randint(4,batch.shape,device=device)
                context=latent[view,batch].float()
            out=model(x[batch],base[batch],context)
            err=(out-t[batch]).square().sum(-1)
            # Smoothly bound the leverage of individual peaks during training. All rows are used.
            loss=(err+.12).pow(.75).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        sched.step()
        if ep%3==0:
            pred=predict(model,x[select],base[select],None if latent is None else latent[:,select])
            val=score(y[select],clip(pred))
            history.append([ep,val])
            if val>best:
                best=val
                epoch=ep
                state={k:v.detach().cpu().clone()for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    pred=predict(model,x[valid],base[valid],None if latent is None else latent[:,valid])
    torch.save(dict(net=state,coef=torch.tensor(coef)),path.with_suffix('.pt'))
    np.save(path.with_suffix('.npy'),pred)
    write(path.with_suffix('.json'),dict(tag=path.name,mode=mode,names=names,best=best,epoch=epoch,history=history,sha=sha(path.with_suffix('.pt')),val=sha(path.with_suffix('.npy'))))
    print(path.name,epoch,best,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    z,tr,s=validate()
    y=truth(z)[:,:,-13:]
    torch.backends.cudnn.deterministic=True
    assert sha(D/'dev_features.npy')==read(D/'features.lock')['features']
    for arg in sys.argv[1:]:
        names=arg.split('-')
        values=data_for(names)
        coef=regression(values[tr],y[tr],1.8,True)
        x,base=arguments(values,coef,'cuda')
        fit_pair(names,'global',x,base,coef,y,tr,s,None)
        latent=reshape_h(torch.as_tensor(np.load(D/'dev_features.npy',mmap_mode='c')[:,:,2816:],device='cuda'))
        fit_pair(names,'spatial',x,base,coef,y,tr,s,latent)
        del latent,x,base

