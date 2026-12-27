from scales import *
def weights(name,offsets,scale_width,device='cpu'):
    size,_,order,factor,_=configs[name]
    _,lo,hi=basis(size,factor,device)
    indices=torch.arange(order,device=device).float()[None,None,:]
    width=(hi-lo)[:,None,None]
    locations=torch.as_tensor(offsets,device=device).reshape(1,-1,1)
    z=1+2*(lo[:,None,None]-locations+1j*scale_width)/width
    root=(z.square()-1).sqrt()
    root=torch.where((z-root).abs()<=1,root,-root)
    phase=torch.log(z-root)
    series=torch.exp(phase*indices)*(2-1*(indices==0))
    taper=torch.cos(indices/order*(math.pi/2))**2
    return (series*taper*2/root/width).to(torch.complex64)
def project(x,name,offsets=(0.,),blur=.008):
    mat=weights(name,offsets,blur).numpy()
    return np.einsum('nfck,fjk->nfcj',x,mat,optimize=True)
def smooth_features(name,data,shift,blur):
    x=project(data,name,shift,blur)
    k=frequencies[None,:,None]*12/299.792458
    u,v,c=x.transpose(2,0,1,3)*1j*k
    f=math.sqrt(configs[name][3])
    base=1-1j*f/np.tan(math.pi/3*f*k)
    det=(u+base)*(v+base)-c*c
    return np.stack([2*(v+base)/det-1,2*(u+base)/det-1,-2*c/det],1)
def probe(name):
    z,tr,s=validate()
    idx=np.flatnonzero(tr)
    np.random.default_rng(34).shuffle(idx)
    idx=idx[:2500]
    y=truth(z)[idx,:,-13:]
    x=np.load(WORK/(name+'.npy'),mmap_mode='r')[idx]
    shifts=[-.035,-.02,-.01,0.,.01,.02,.035]
    rows=[]
    for im in [.004,.018,.05]:
        p=smooth_features(name,x,shifts,im)[:,:2]
        for swap in [False,True]:
            for conjugate in [False,True]:
                q=p[:,::-1] if swap else p
                if conjugate:q=q.conjugate()
                q=q-q.mean((0,1),keepdims=True)
                t=y-y.mean((0,1),keepdims=True)
                slope=(q.conj()*t[...,None]).sum((0,1))/(abs(q)**2).sum((0,1))
                err=(abs(t[...,None]-q*slope)**2).sum((0,1))
                r=1-err/(abs(t)**2).sum((0,1))[:,None]
                rows.append((r.max(1).mean(),im,swap,conjugate,r,shifts,slope))
    for val,im,swap,conj,r,shifts,slope in sorted(rows,key=lambda row:-row[0])[:2]:
        best=r.argmax(1)
        print(name,im,swap,conj,round(val,4),'r2',np.round(r.max(1),3),'shifts',np.array(shifts)[best],'angle',np.angle(slope[np.arange(13),best],deg=True).round(),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:probe(name)

