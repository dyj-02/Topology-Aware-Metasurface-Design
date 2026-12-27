import scales as sc
from scales import *

import localfit as fit
# Additional feature dimensions use narrower geometric spectral windows. 
grid={
    'sharp': (32,6,448,3.5,'contact'),
    'sharp48': (48,4,448,3.5,'contact'),
    'strip': (48,4,448,3.5,'wider'),
    
    'large':(64,3,512,3.5,'contact'),
    'slim':(48,4,448,3.5,'slim'),
    'wide32':(32,6,448,3.5,'wider'),
    'bent':(48,4,448,3.5,'offset'),
    'even':(48,4,448,3.5,'axis')
}
original=sc.links
def revised(gene,name,device):
    size,aa,_,_,kind=configs[name]
    if kind in ['contact','offset']:return original(gene,name,device)
    m=mask(gene,size,True,aa,device)
    if kind=='axis':
        return torch.stack([((m+torch.roll(m,-1,d))>=1.45).float() for d in [-1,-2]],1)
    m=(m>=(.375 if kind=='wider' else .625)).float()
    return torch.stack([m*torch.roll(m,-1,d) for d in [-1,-2]],1)
configs.update(grid)
sc.links=revised
def prepare(name,raw):
    return np.concatenate([
        fit.contract(name,raw,[-.009,-.006,-.004,-.002,0,.002,.004,.006,.009],.0005),
        fit.contract(name,raw,[-.006,0.,.006],.006)],axis=-1)
def sweep(arms):
    z,tr,s=validate()
    ix=np.random.default_rng(196).choice(np.where(tr)[0],600,replace=False)
    y=truth(z)[ix,:,-13:]
    np.save(WORK/'sample.npy',ix)
    for name in arms:
        start=time.time()
        f=WORK/('screen_'+name+'.npy')
        if f.exists():
            a=np.load(f)
        else:
            data=features(z['gene'][ix],name,'cuda')
            a=prepare(name,data)
            np.save(f,a)
        x=a[:,:2]
        x=x-x.mean((0,1),keepdims=True)
        t=y-y.mean((0,1),keepdims=True)
        slope=(x.conj()*t[...,None]).sum((0,1))/(abs(x)**2).sum((0,1))
        e=(abs(t[...,None]-x*slope)**2).mean((0,1))
        print(name,'best & base',round(1-e.min(1).mean()/y.var(),4),round(1-e[:,4].mean()/y.var(),4),
              'indexes',e.argmin(1),round(time.time()-start,1),flush=True)
def build(arms):
    z,tr,s=validate()
    for name in arms:
        start=time.time()
        p=WORK/(name+'_tokens.npy')
        if p.with_suffix('.json').exists():continue
        values=[]
        for first in range(0,len(tr),1024):
            raw=features(z['gene'][first:first+1024],name,'cuda')
            values.append(prepare(name,raw))
        value=np.concatenate(values)
        ix=np.load(WORK/'sample.npy')
        drift=float(abs(value[ix]-np.load(WORK/('screen_'+name+'.npy'))).max())
        assert drift<.001
        np.save(p,value)
        write(p.with_suffix('.json'),dict(sha=sha(p),drift=drift,seconds=time.time()-start))
        print(name,round(time.time()-start,1),drift,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='screen':sweep(sys.argv[2:])
    else:build(sys.argv[2:])

