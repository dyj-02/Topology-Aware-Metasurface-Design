import numpy as np
def project(p):
 return p/np.maximum(abs(p),1.)
def coef(y,x,alpha):
 n,f,l=x.shape;B=x.transpose(1,0,2)
 gram=(B.conj().transpose(0,2,1)@B).real
 b=(B.conj().transpose(0,2,1)@y.T[...,None]).real
 w=np.linalg.solve(gram+np.eye(l)*alpha,b)
 return w[:,:,0]
def blend_train(y,ps,amount):
 # Shrink toward v5. Smooth adjacent integer and offset grids separately.
 d=ps-ps[:,:,:,:1];X=d[:,:,:,1:].reshape(-1,33,d.shape[-1]-1)
 q=(y-ps[:,:,:,0]).reshape(-1,33)
 a=coef(q,X,amount)
 W=np.eye(33)
 for i in range(33):
  for j in (i-2,i+2):
   if 0<=j<33:W[i,j]=.33
  for j in (i-1,i+1):
   if 16<=j<33 and i>=16:W[i,j]=.25
 W/=W.sum(1)[:,None]
 a=W@a
 return np.column_stack([1-a.sum(1),a])
def calx(p,ps,mode):
 # Calibration features are functions of the prediction alone, shared by both ports.
 y=ps[:,:,:,0];g=ps[:,:,:,1];h=ps[:,:,:,2]
 v=abs(p);m=abs(y-g)
 other=p[:,::-1]
 low=np.concatenate([p[:,:,:1],p[:,:,:-1]],2)
 hi=np.concatenate([p[:,:,1:],p[:,:,-1:]],2)
 near=(low+hi)/2
 available=[np.ones_like(p),p,p*(v-.8),p*(v-.8)**2,m*p,(y-g)*m,(g-h),p*(abs(other)-.8),near-p,other-p,(y-g)*(v-.8), (near-p)*abs(near-p)]
 if mode==2:
  available.extend([v,v**2,near*np.conj(p), (other-p)*m,(other-p)*abs(other-p),other*abs(near-p), (hi-low),p**2,other**2,near**2,other*np.conj(p), (p-y)*abs(y),p*abs(near-other)])
 return np.stack(available,-1).astype(complex)
def calibrate(inp,w,params):
 p=np.sum(inp*w,axis=-1)
 if params is None:return p
 if params['mode']==0:return project(p)
 X=calx(p,inp,params['mode'])
 z=np.array(params['re'])+1j*np.array(params['im'])
 return project(p+(X*z).sum(-1))
def train_cal(y,inp,w,mode,lam):
 if mode==0:return dict(mode=0)
 p=(inp*w).sum(-1);X=calx(p,inp,mode)
 B=X.reshape(-1,33,X.shape[-1]).transpose(1,0,2)
 R=(y-p).reshape(-1,33).T[...,None]
 H=B.conj().transpose(0,2,1)
 z=np.linalg.solve(H@B+np.eye(B.shape[-1])*lam,H@R)[:,:,0]
 return dict(mode=mode,re=z.real.tolist(),im=z.imag.tolist())
def r2(y,p):return float(1-np.mean(abs(y-p)**2)/np.var(y.astype(complex)))
def crossfit(y,ps,groups):
 rng=np.random.default_rng(4886);ids=np.unique(groups);rng.shuffle(ids)
 trials={}
 for fold in np.array_split(ids,5):
  b=np.isin(groups,fold);a=~b
  for amount in [1.,5.,20.]:
   w=blend_train(y[a],ps[a],amount)
   for mode,lam in [(0,0),(1,1.),(1,8.),(1,30.),(2,5.),(2,30.)]:
    param=train_cal(y[a],ps[a],w,mode,lam)
    v=calibrate(ps[b],w,param)
    key=amount,mode,lam
    if key not in trials:trials[key]=np.empty_like(y)
    trials[key][b]=v
 rows=sorted([(r2(y,v),*k)for k,v in trials.items()],reverse=True)
 _,a,m,l=rows[0];w=blend_train(y,ps,a)
 return dict(weights=w.tolist(),cal=train_cal(y,ps,w,m,l),inner=rows)

