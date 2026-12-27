"""Low-band geometry descriptors using the frozen spectral geometry operators."""
import os,sys,time,hashlib,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
W=Path(__file__).resolve().parent
V10=W.parent/'spectral_v10'
V8=W.parent/'performance_v8'
V6=W.parent/'inverse_geometry_v6'
DB=W.parents[1]/'projects/cnn_fusion_33grid_only_20261209'
sys.path.insert(0,str(V10))
import numpy as np, torch
import scales as sc
from scales import sha,read,write,clip,score
FREQUENCIES=np.arange(2.,12.,.5)
GRIDS={'coarse':(32,6,768,3.50,'contact'),'main':(48,4,1280,3.54,'contact'),
       'fine':(64,3,1536,3.54,'contact'),'border':(48,4,960,3.58,'offset')}
def labels(z):
    return np.stack([np.exp(z['a_'+k].astype(float)*np.log(10)/20+1j*np.deg2rad(z['p_'+k].astype(float)))for k in 'xy'],1)
def development():
    z=np.load(DB/'canonical_development.npz')
    assert sha(DB/'canonical_development.npz')==read(V10/'lock.json')['dataset']
    np.testing.assert_array_equal(z['freqs'][:20],FREQUENCIES)
    baseline=np.load(V8/'validation.npz')
    high=np.load(V10/'validation.npz')
    tr=z['split']==0
    s=high['screen']
    assert [int(tr.sum()),int(s.sum()),int((~s).sum())]==[6163,678,659]
    y=labels(z)
    np.testing.assert_allclose(y[~tr],baseline['truth'],atol=1e-9)
    np.testing.assert_array_equal(high['group'],z['split_group'][~tr])
    np.testing.assert_array_equal(baseline['screen'],s)
    assert not set(z['split_group'][tr])&set(z['split_group'][~tr])
    assert not set(high['group'][s])&set(high['group'][~s])
    old=np.concatenate([baseline['pred'][:,:,:20],high['pred']],axis=2)
    return z,tr,s,y,old

def project(moments,lo,hi,freq,factor):
    length=moments.shape[-1]
    order=torch.arange(length,device=moments.device,dtype=torch.float32)
    width=(hi-lo)[:,None,None]
    offsets=torch.tensor([-.012,-.008,-.005,-.003,-.002,-.001,-.0005,0.,.0005,.001,.002,.004,.008,-.003,0.,.003],device=lo.device)
    # Smaller frequency-dependent shifts and both broad and narrow projections.
    k=torch.as_tensor(freq*12/299.792458,dtype=torch.float32,device=lo.device)[:,None]
    spread=(k/.44).clamp(.13,1.)
    shift=offsets[None,:]*spread
    blur=torch.where(torch.arange(len(offsets),device=lo.device)<13,.00025,.004)*spread
    z=1+2*(lo[:,None,None]-shift[...,None]+1j*blur[...,None])/width
    root=(z.square()-1).sqrt()
    root=torch.where((z-root).abs()<=1,root,-root)
    coeff=torch.exp(torch.log(z-root)*order)*(2.-(order==0).float())*torch.cos(order/length*(np.pi/2)).square()*2/root/width
    # Contract the polynomial coefficients on the same device as the geometry moments.
    values=torch.einsum('nfck,fjk->nfcj',moments.to(torch.complex64),coeff)
    u,v,c=(values*1j*k[:,None,:]).unbind(2)
    ref=1-1j*np.sqrt(factor)/torch.tan(np.pi/3*np.sqrt(factor)*k)
    det=(u+ref)*(v+ref)-c.square()
    return torch.stack([2*(u+ref)/det-1,2*(v+ref)/det-1,-2*c/det],1)

@torch.inference_mode()
def features(gene,key,device,progress=False):
    size,aa,order,factor,method=GRIDS[key]
    sc.configs[key]=GRIDS[key]
    result=[]
    start=time.time()
    batch={32:48,48:24,64:16}[size]
    (xx,yy,xy),lo,hi=sc.basis(size,factor,device,FREQUENCIES)
    for i in range(0,len(gene),batch):
        edge=sc.links(gene[i:i+batch],key,device)[:,None,None]
        state=edge*torch.eye(2,device=device)[None,None,:,:,None,None]
        state=state.expand(-1,len(FREQUENCIES),-1,-1,-1,-1).contiguous()
        prev=None
        records=[]
        for j in range(order):
            records.append(state.mean((-2,-1)))
            if j+1==order:break
            x,y=torch.fft.rfft2(state).unbind(3)
            transform=torch.stack([xx*x+xy*y,xy.conj()*x+yy*y],3)
            step=state-2*edge*torch.fft.irfft2(transform,s=(size,size))
            prev,state=state,step if j==0 else 2*step-prev
        a=torch.stack(records,-1)
        moments=torch.stack([a[:,:,0,0],a[:,:,1,1],(a[:,:,0,1]+a[:,:,1,0])*.5],2)
        result.append(project(moments,lo,hi,FREQUENCIES,factor).cpu().numpy())
        if progress and i%(batch*32)==0:print(key,i,len(gene),round(time.time()-start,2),flush=True)
    values=np.concatenate(result)
    assert np.isfinite(values).all()
    return values

if __name__=='__main__':
    z,tr,s,y,base=development()
    for key in sys.argv[1:]:
        path=W/(key+'.npy')
        if path.with_suffix('.json').is_file() and sha(path)==read(path.with_suffix('.json'))['sha']:continue
        start=time.time()
        values=features(z['gene'],key,'cuda',True)
        np.save(path,values)
        write(path.with_suffix('.json'),dict(sha=sha(path),code=sha(W/'geometry11.py'),duration=time.time()-start,shape=values.shape))
        print(key,'done',values.shape,time.time()-start,flush=True)

