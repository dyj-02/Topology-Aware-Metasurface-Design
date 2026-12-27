import sys, os, math, time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
WORK = Path(__file__).resolve().parent
V9 = WORK.parent / 'band12_18_v9'
sys.path.insert(0, str(WORK.parent/'performance_v8'))
from operators import O,P,D,V,dev,truth,sha,write,read,mask,torch,np
from mix8 import score,clip

frequencies = np.arange(12,18.01,.5)
# Dimensionless directional filters for a geometric feature map. No field or port data.
configs = {
 'local': (32, 6, 192, 3.5, 'contact'),
 'fine': (48, 4, 192, 3.5, 'contact'),
 'partial': (48, 4, 192, 3.5, 'offset'),
 'deep': (64, 3, 192, 3.5, 'contact'),
}
def basis(size, factor, device, scales=frequencies):
    fy,fx = torch.meshgrid(torch.fft.fftfreq(size,device=device),torch.fft.rfftfreq(size,device=device),indexing='ij')
    dx,dy = [1-torch.exp(-2j*torch.pi*k) for k in [fx,fy]]
    radial = (abs(dx).square()+abs(dy).square()).sqrt().clamp_min(1e-5)
    q = radial*size/(2*math.pi)
    dc = q<.5
    q = q.clamp_min(.99)
    scale = torch.tensor(scales*12/299.792458,dtype=torch.float32,device=device)[:,None,None]
    a = (q.square()-scale.square()).sqrt()
    delta = q.square()-factor*scale.square()
    h = delta.abs().clamp_min(1e-10).sqrt()
    c = torch.where(delta>0,h/torch.tanh(math.pi/3*h),h/torch.tan(math.pi/3*h))
    long = a*delta/(delta+factor*c*a)
    trans = -scale.square()/(a+c)
    long[:,dc]=0.
    trans[:,dc]=0.
    low = torch.minimum(long,trans).amin((-1,-2),keepdim=True)-.0002
    high = torch.maximum(long,trans).amax((-1,-2),keepdim=True)+.0002
    slope = (long-trans)/(high-low)
    intercept = (trans-low)/(high-low)
    xx = intercept+slope*(abs(dx)/radial)**2
    yy = intercept+slope*(abs(dy)/radial)**2
    xy = slope*dx.conj()*dy/radial**2
    return tuple(v[None,:,None] for v in [xx,yy,xy]),low.flatten(),high.flatten()

def links(gene, name, device):
    size,aa,_,_,method=configs[name]
    m=mask(gene,size,True,aa,device)
    if method=='contact':
        m=(m>=.5).float()
        return torch.stack([m*torch.roll(m,-1,d) for d in [-1,-2]],1)
    if method=='offset':
        return torch.stack([((m+torch.roll(m,-1,d))>=1.125).float() for d in [-1,-2]],1)
    raise ValueError(method)
@torch.inference_mode()
def features(gene,name,device):
    size,aa,order,factor,method=configs[name]
    (xx,yy,xy),_,_=basis(size,factor,device)
    outputs=[]
    batch={32:56,48:24,64:16}[size]
    for start in range(0,len(gene),batch):
        edge=links(gene[start:start+batch],name,device)[:,None,None]
        state=edge*torch.eye(2,device=device)[None,None,:,:,None,None]
        state=state.expand(-1,len(frequencies),-1,-1,-1,-1).contiguous()
        previous=None
        moments=[]
        for j in range(order):
            moments.append(state.mean((-2,-1)))
            if j+1==order:break
            x,y=torch.fft.rfft2(state).unbind(3)
            transformed=torch.stack((xx*x+xy*y,xy.conj()*x+yy*y),3)
            step=state-2*edge*torch.fft.irfft2(transformed,s=(size,size))
            previous,state=state,step if j==0 else 2*step-previous
        matrix=torch.stack(moments,-1)
        compact=torch.stack([matrix[:,:,0,0],matrix[:,:,1,1],.5*(matrix[:,:,0,1]+matrix[:,:,1,0])],2)
        outputs.append(compact.cpu().numpy())
    result=np.concatenate(outputs)
    assert np.isfinite(result).all() and abs(result).max()<1.001
    return result

def validate():
    z,tr,s=dev()
    assert sha(P/'canonical_development.npz')==read(V9/'plan.json')['dev']
    np.testing.assert_array_equal(z['freqs'][-13:],frequencies)
    np.testing.assert_array_equal(tr,np.load(D/'index.npz')['split']==0)
    for field in ['gene','sample_id','split_group','physical_sha256','units']:
        np.testing.assert_array_equal(z[field],np.load(D/'index.npz')[field])
    assert not set(z['split_group'][tr])&set(z['split_group'][~tr])
    np.testing.assert_array_equal(s,np.load(V9/'val.npz')['screen'])
    np.testing.assert_allclose(truth(z)[~tr,:,-13:],np.load(V9/'val.npz')['truth'])
    return z,tr,s

if __name__=='__main__':
    z,tr,s=validate()
    for name in sys.argv[1:]:
        start=time.time()
        path=WORK/(name+'.npy')
        x=features(z['gene'],name,'cuda')
        g=z['gene'][:10].reshape(10,-1,2)
        turned=np.stack([-g[:,:,1],g[:,:,0]],2).reshape(10,-1)
        check=features(turned,name,'cuda')
        drift=float(abs(check-x[:10,:,[1,0,2]]*np.array([1,1,-1])[None,None,:,None]).max())
        assert drift<2e-4,drift
        np.save(path,x)
        write(path.with_suffix('.json'),dict(sha=sha(path),code=sha(Path(__file__)),seconds=time.time()-start,rotation=drift))
        print(name,x.shape,drift,round(time.time()-start,2),flush=True)

