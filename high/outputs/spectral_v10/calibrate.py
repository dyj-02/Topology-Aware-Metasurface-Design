from resolve import *
import torch.nn as nn
import torch.nn.functional as F

def data_for(names):
    blocks = []
    for key in names:
        file = WORK/(key+'_tokens.npy')
        assert sha(file)==read(file.with_suffix('.json'))['sha']
        blocks.append(np.load(file))
    return np.stack(blocks,axis=3)

def regression(x,y,penalty,robust):
    # Solve the small complex readout on original training rows, jointly for both axes.
    a=x[:,:2].reshape(-1,13,x.shape[3]*x.shape[4]).transpose(1,0,2).astype(complex)
    a=np.concatenate([a,np.ones_like(a[:,:,:1])],-1)
    t=y.reshape(-1,13).T[:,:,None]
    w=np.ones_like(t.real)
    for j in range(4 if robust else 1):
        transposed=(w*a.conj()).transpose(0,2,1)
        c=np.linalg.solve(transposed@a+np.eye(a.shape[-1])*penalty,transposed@t)
        w=1/(1+(abs(a@c-t)/.25)**2)**.33
    return c[:,:,0]

def arguments(values,coef,device):
    x=torch.tensor(values,device=device)
    coeff=torch.as_tensor(coef,dtype=torch.complex64,device=device)
    diag=x[:,:2].flatten(3)
    linear=(diag*coeff[None,None,:,:-1]).sum(-1)+coeff[None,None,:,-1]
    linear=linear/linear.abs().clamp(min=1)
    cross=x[:,2].flatten(2)
    ref=(cross*coeff[None,:,:-1]).sum(-1)
    ref=ref/ref.abs().clamp(min=1)
    even=cross*ref.unsqueeze(-1)
    parity=cross*ref.unsqueeze(-1).conj()
    shared=torch.cat([even,parity],-1)
    common=shared[:,None].expand(-1,2,-1,-1)
    center=diag-linear.unsqueeze(-1)
    seed=torch.stack([linear,linear.flip(1),ref[:,None].expand(-1,2,-1)**2],-1)
    raw=torch.cat([seed,center,center.flip(1),common],-1)
    return torch.view_as_real(raw).flatten(3),torch.view_as_real(linear)

class Correction(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mu',torch.zeros(13,width))
        self.register_buffer('sd',torch.ones(13,width))
        self.project=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,96))
        self.frequency=nn.Parameter(torch.randn(1,13,96)*.2)
        self.mix=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,96))
        self.convolution=nn.Sequential(nn.Conv1d(96,96,3,padding=1),nn.SiLU(),nn.Dropout(.12),nn.Conv1d(96,96,3,padding=1))
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,2))
        if mode=='gate':
            self.weights=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,(width-6)//4))
    def forward(self,x,base):
        normalized=((x-self.mu)/self.sd).clamp(-8,8)
        z=self.project(normalized)+self.frequency
        hidden=z+self.mix(z)
        hidden=hidden+self.convolution(hidden.transpose(1,2)).transpose(1,2)
        out=base+.25*self.head(hidden)
        if self.mode=='gate':
            weights=self.weights(hidden)
            residual=x[...,6:6+weights.shape[-1]].reshape(*x.shape[:2],-1,2)
            a,b=weights.reshape_as(residual).unbind(-1)
            r,i=residual.unbind(-1)
            out=out+.15*torch.stack([(a*r-b*i).sum(-1),(a*i+b*r).sum(-1)],-1)
        return out

def run(names,mode,values,y,tr,s,device):
    key='-'.join(names)+'_'+mode
    root=WORK/'nets'/key
    if root.with_suffix('.json').exists():return
    assert not (WORK/'lock.json').exists()
    start=time.time()
    coef=regression(values[tr],y[tr],1.8,mode!='ridge')
    x,base=arguments(values,coef,device)
    valid=np.where(~tr)[0]
    selected=valid[s]
    baseline=torch.view_as_complex(base.contiguous()).cpu().numpy().astype(complex)
    def save(state,estimate,history,epoch):
        torch.save(state,root.with_suffix('.pt'))
        np.save(root.with_suffix('.npy'),estimate)
        best=score(y[selected],clip(estimate[s]))
        print(key,epoch,round(best,7),round(time.time()-start,1),flush=True)
        write(root.with_suffix('.json'),dict(tag=key,mode=mode,names=names,best=best,epoch=epoch,history=history,sha=sha(root.with_suffix('.pt')),val=sha(root.with_suffix('.npy'))))
    state={'coef':torch.tensor(coef)}
    if mode in ['ridge','robust']:
        save(state,baseline[valid],[],0)
        return
    torch.manual_seed(73)
    net=Correction(x.shape[-1],mode).to(device)
    net.mu.copy_(x[tr].mean((0,1)))
    net.sd.copy_(x[tr].std((0,1)).clamp_min(.02))
    idx=torch.as_tensor(np.where(tr)[0],device=device)
    label=torch.view_as_real(torch.tensor(y.astype('complex64'),device=device))
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.02,fused=True)
    epochs=42
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0018,total_steps=epochs,pct_start=.1)
    best=-10
    hist=[]
    for ep in range(1,epochs+1):
        net.train()
        for j in torch.randperm(len(idx)*2,device=device).split(512):
            i=idx[j//2]
            k=j%2
            out=net(x[i,k],base[i,k])
            e=(out-label[i,k]).square().sum(-1)
            loss=e.mean() if mode=='gate' else (e+.05).sqrt().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        scheduler.step()
        if ep%2==0:
            val=score(y[selected],clip(fit.predict(net,x[selected],base[selected])))
            hist.append([ep,val])
            if val>best:
                best=val
                state['net']={k:v.detach().cpu().clone()for k,v in net.state_dict().items()}
                epoch=ep
    net.load_state_dict(state['net'])
    save(state,fit.predict(net,x[valid],base[valid]),hist,epoch)
if __name__=='__main__':
    z,tr,s=validate()
    y=truth(z)[:,:,-13:]
    torch.backends.cudnn.deterministic=True
    for key in sys.argv[1:]:
        names=key.split('-')
        values=data_for(names)
        for mode in ['ridge','robust','sequence','gate']:
            run(names,mode,values,y,tr,s,'cuda')

