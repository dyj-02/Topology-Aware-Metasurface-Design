from mix8 import *
def stats(y,p):
 n,k=p.shape[-1],p.shape[-2]
 d=(p[...,1:]-p[...,:1]).reshape(-1,k,n-1).transpose(1,0,2)
 err=(y-p[...,0]).reshape(-1,k).T[...,None]
 H=d.conj().transpose(0,2,1)
 return H@d,H@err
def regress(info,lam,s,kind):
 h,u=info;k,n=h.shape[:2]
 i=np.arange(k);S=np.exp(-.5*((i[:,None]-i[None,:])/s)**2)
 if k==20:S*=np.where((i[:,None]%2!=i[None,:]%2)&(i[:,None]<16)&(i[None,:]<16),.04,1.)
 S/=S.sum(1,keepdims=True)
 def agg(a):return np.einsum('ij,jkl->ikl',S,a.real if kind=='real' else a)
 w=np.linalg.solve(agg(h)+lam*np.eye(n),agg(u))[:,:,0]
 return np.column_stack([1-w.sum(1),w])
def search(y,p,g):
 ge=np.unique(g);np.random.default_rng(2239).shuffle(ge)
 folds=[]
 for t in np.array_split(ge,5):
  b=np.isin(g,t);folds.append((b,stats(y[~b],p[~b])))
 tests=[]
 for kind in ['real','complex']:
  for lam in [.8,4.,16.,64.]:
   for s in [.4,1.2,3.,16.]:
    v=np.empty_like(y)
    for b,info in folds:v[b]=clip((p[b]*regress(info,lam,s,kind)).sum(-1))
    tests.append([score(y,v),lam,s,kind])
 a=max(tests);w=regress(stats(y,p),*a[1:])
 return dict(params=a,weights=w.real.tolist(),imag=w.imag.tolist())
def blend(ps,mix):
 out=[]
 for band,idx in [('lo',slice(None,20)),('hi',slice(-13,None))]:
  m=mix[band];w=np.asarray(m['weights'])+1j*np.asarray(m['imag'])
  out.append(sum(ps[k][:,:,idx]*w[:,j] for j,k in enumerate(m['names'])))
 return np.concatenate(out,2)

