"""Run from the repository root with python run.py score or field-score."""
from pathlib import Path
import hashlib,numpy as np,json,sys,csv
D=Path(__file__).resolve().parents[1]/'data'
def read(k):return json.loads((D/k).read_text(encoding='utf-8-sig'))
def get():
 manifest=read('replay.json')
 for k,f in [('test','test.npz'),('data','canonical_all.npz'),('baseline','rebuilt.npz'),('lock','lock.json'),('topology','topology_all.npz')]:
  with (D/f).open('rb')as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==manifest[k]
 z=np.load(D/'canonical_all.npz');t=np.load(D/'test.npz');old=np.load(D/'rebuilt.npz')
 idx=np.flatnonzero(z['split']==2)
 assert np.bincount(z['split']).tolist()==[6163,1337,1308]
 sets=[set(z['split_group'][z['split']==i])for i in range(3)]
 assert [len(g)for g in sets]==[6152,1336,1306]
 assert len(set.union(*sets))==8794
 for item in [t,old]:
  np.testing.assert_array_equal(item['row'],idx)
  np.testing.assert_array_equal(item['sample_id'],z['sample_id'][idx])
 np.testing.assert_array_equal(t['group'],z['split_group'][idx])
 np.testing.assert_array_equal(t['uid'],z['units'][idx])
 np.testing.assert_array_equal(z['freqs'],np.arange(2.,18.01,.5))
 phase=np.stack([z['p_'+k][idx].astype(float) for k in 'xy'],1)
 mag=10**(np.stack([z['a_'+k][idx].astype(float) for k in 'xy'],1)/20)
 y=mag*np.exp(1j*np.deg2rad(phase));p=t['prediction']
 assert y.shape==p.shape==(1308,2,33) and np.isfinite(y).all() and np.isfinite(p).all()
 assert (abs(y)>0).all() and (abs(p)>0).all()
 e=abs((np.angle(p,deg=True)-phase+180)%360-180)
 np.testing.assert_allclose(e,abs(np.angle(p*y.conj(),deg=True)),atol=1e-10,rtol=0)
 np.testing.assert_allclose(abs(y-p)**2,(abs(p)-mag)**2+4*abs(p)*mag*np.sin(np.deg2rad(e)/2)**2,atol=1e-12)
 return y,p,old['prediction'],e,t['group']
def ci(y,a,p,g):
 keys,j=np.unique(g,return_inverse=True)
 def agg(x):return np.bincount(j,weights=x.sum((1,2)))
 terms=np.stack([np.bincount(j)*y.shape[1]*y.shape[2],agg(y.real),agg(y.imag),agg(abs(y)**2),agg(abs(y-a)**2),agg(abs(y-p)**2)],1)
 rng=np.random.default_rng(3471);scores=[]
 for _ in range(40):
  n,r,i,q,old,new=terms[rng.integers(len(keys),size=(250,len(keys)))].sum(1).T
  den=q-(r*r+i*i)/n
  scores.extend(zip(1-new/den,(old-new)/den))
 return np.quantile(scores,[.025,.975],axis=0)
def score():
 y,p,a,e,g=get()
 for lab,sl in [('2-18',slice(None)),('2-11.5',slice(20)),('12-18',slice(20,None))]:
  t,b,c=y[:,:,sl],p[:,:,sl],a[:,:,sl]
  ref=read('summary.json')[lab]
  r2=lambda z,k:1-(abs(z-k)**2).sum()/(abs(z-z.mean())**2).sum()
  val=dict(r2=r2(t,b),mae=abs(t-b).mean(),amp_mae=abs(abs(t)-abs(b)).mean(),angle_deg=e[:,:,sl].mean(),x=r2(t[:,0],b[:,0]),y=r2(t[:,1],b[:,1]))
  bounds=ci(t,c,b,g)
  for k,v in val.items():assert abs(v-ref['new'][k])<1e-10
  np.testing.assert_allclose(bounds,np.array([ref['bounds']['new'],ref['bounds']['delta']]).T,atol=1e-10)
  print(lab,'GHz', {k:round(float(v),7)for k,v in val.items()},'95% CI',bounds[:,0])
 print('Phase median / p95 / >90 deg count',np.quantile(e,[.5,.95]),(e>90).sum())
def field(path):
 t=np.load(path);z=np.load(D/'canonical_all.npz')
 y,p,b,s=(t[k]for k in ['truth','pred','train_mean','scale'])
 idx=t['row'];assert len(np.unique(idx))==273 and (z['split'][idx]==2).all()
 np.testing.assert_array_equal(z['units'][idx],t['uid'])
 assert y.shape==p.shape==(273,33,16,16)
 def dm(x):return x-x.mean(1,keepdims=True)
 def skill(a,d,m,axis=None):return 1-((a-d)**2).sum(axis)/((a-m)**2).sum(axis)
 axis=(0,2,3)
 res=skill(y/s,p/s,b/s);change=skill(dm(y),dm(p),dm(b))
 fraction=1-(dm(y-b)**2).sum()/((y-b)**2).sum()
 print('Field map skill / frequency-dependent skill / static fraction',res,change,fraction)
 np.testing.assert_allclose([res,change,fraction],[.87451249,.304094525,.938196254],atol=1e-7)
 return np.stack([np.arange(2,18.01,.5),skill(y,p,b,axis),skill(dm(y),dm(p),dm(b),axis)],1)
if __name__=='__main__':
 if len(sys.argv)==1:score()
 else:print(field(sys.argv[1]))

