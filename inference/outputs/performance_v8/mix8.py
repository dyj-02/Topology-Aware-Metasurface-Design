import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
def clip(v):return v/np.maximum(1,abs(v))
def score(y,p):return float(1-np.mean(abs(y-p)**2)/np.var(y))
def weights(y,p,alpha,spread):
 n,k=p.shape[-1],p.shape[-2]
 # Shrink new corrections toward V6, not an unconstrained per-point stack.
 d=(p[...,1:]-p[...,:1]).reshape(-1,k,n-1).transpose(1,0,2)
 err=(y-p[...,0]).reshape(-1,k).T[...,None]
 H=d.conj().transpose(0,2,1)
 i=np.arange(k)
 S=np.exp(-.5*((i[:,None]-i[None,:])/spread)**2)
 if k==20:S*=np.where((i[:,None]%2!=i[None,:]%2)&(i[:,None]<16)&(i[None,:]<16),.04,1.)
 S/=S.sum(1,keepdims=True)
 agg=lambda x:np.einsum('ij,jkl->ikl',S,x.real)
 w=np.linalg.solve(agg(H@d)+alpha*np.eye(n-1),agg(H@err))[:,:,0]
 return np.column_stack([1-w.sum(1),w])
def learn(y,p,g):
 ge=np.unique(g);rng=np.random.default_rng(2239);rng.shuffle(ge);folds=np.array_split(ge,5);tests=[]
 for lam in [.8,4.,16.,64.]:
  for s in [.4,1.2,3.,16.]:
   v=np.zeros_like(y)
   for test in folds:
    b=np.isin(g,test);a=~b
    w=weights(y[a],p[a],lam,s);v[b]=clip((p[b]*w).sum(-1))
   tests.append([score(y,v),lam,s])
 a=max(tests)
 return dict(params=a,weights=weights(y,p,*a[1:]).tolist())
def merge(ps,mix):
 out=[]
 for band,idx in [('lo',slice(None,20)),('hi',slice(-13,None))]:
  m=mix[band]
  out.append(sum(ps[k][:,:,idx]*np.array(m['weights'])[:,j]for j,k in enumerate(m['names'])))
 return np.concatenate(out,2)

