from shape import *
P=O.parents[1]/'projects/cnn_fusion_33grid_only_20261209'
V=O.parent/'inverse_geometry_v6';D=O.parent/'staged_fusion_v5'
# Dimensionless shape filters sampled at fixed, label-independent scale points.
spec={'A':(48,4,128,[.18,.29,.4,.5,.59,.65,.71,.75]),'B':(64,3,144,[.22,.39,.51,.60,.66,.70,.735,.765])}
def multipliers(n,scales,device):
 y,x=torch.meshgrid(torch.fft.fftfreq(n,device=device),torch.fft.rfftfreq(n,device=device),indexing='ij')
 dx=1-torch.exp(-2j*np.pi*x);dy=1-torch.exp(-2j*np.pi*y)
 r=(abs(dx)**2+abs(dy)**2).sqrt().clamp_min(1.e-6)
 q=r*n/(2*np.pi);zero=q<.5;q=q.clamp_min(1)
 u=torch.tensor(scales,device=device)[:,None,None]
 a=(q*q-u*u).sqrt();sq=q*q-4.3*u*u;h=sq.abs().clamp_min(1e-8).sqrt()
 c=torch.where(sq>0,h/torch.tanh(1.0472*h),h/torch.tan(1.0472*h))
 long=a*sq/(sq+4.3*c*a);trans=-u*u/(a+c)
 long[:,zero]=0;trans[:,zero]=0
 lo=torch.minimum(long,trans).amin((-1,-2),keepdim=True)-.002
 hi=torch.maximum(long,trans).amax((-1,-2),keepdim=True)+.002
 diff=(long-trans)/(hi-lo)
 xx=(trans-lo)/(hi-lo)+diff*(dx.abs()/r)**2
 yy=(trans-lo)/(hi-lo)+diff*(dy.abs()/r)**2
 xy=diff*dx.conj()*dy/r**2
 return [z[None,:,None] for z in (xx,yy,xy)]
@torch.inference_mode()
def runblocks(g,arm,device):
 n,aa,L,u=spec[arm];xx,yy,xy=multipliers(n,u,device);ans=[]
 for i in range(0,len(g),32):
  m=mask(g[i:i+32],n,True,aa,device)
  if arm=='A':
   m=(m>=.5).float()
   v=torch.stack([m*torch.roll(m,-1,d) for d in [-1,-2]],1)
  else:
   m=torch.where(m>.22,m,0.)
   v=torch.stack([torch.minimum(m,torch.roll(m,-1,d)) for d in [-1,-2]],1).sqrt()
  v=v[:,None,None];z=v*torch.eye(2,device=device)[None,None,:,:,None,None]
  z=z.expand(-1,len(u),-1,-1,-1,-1).contiguous();prev=None;out=[]
  for j in range(L):
   b=(v*z).mean((-2,-1));out.append(torch.stack([b[:,:,0,0],b[:,:,1,1],.5*(b[:,:,0,1]+b[:,:,1,0])],2))
   if j==L-1:break
   p,q=torch.fft.rfft2(v*z).unbind(3)
   w=torch.fft.irfft2(torch.stack((xx*p+xy*q,xy.conj()*p+yy*q),3),s=(n,n))
   f=z-2*v*w;prev,z=z,f if j==0 else 2*f-prev
  ans.append(torch.stack(out,-1).cpu().numpy())
 a=np.concatenate(ans);assert np.isfinite(a).all() and abs(a).max()<1.01
 return a
def dev():
 z=np.load(P/'canonical_development.npz');s=z['split'];g=z['split_group']
 assert np.bincount(s).tolist()==[6163,1337] and not set(g[s==0])&set(g[s==1])
 prior=np.load(V/'validation.npz');mask0=prior['screen'];np.testing.assert_array_equal(g[s==1],prior['group'])
 assert not set(g[s==1][mask0])&set(g[s==1][~mask0])
 return z,s==0,mask0
def truth(z):
 return np.stack([10**(z['a_'+k].astype(float)/20)*np.exp(1j*np.deg2rad(z['p_'+k].astype(float))) for k in 'xy'],1)
if __name__=='__main__':
 z,tr,b=dev();g=z['gene']
 for arm in sys.argv[1:]:
  start=time.time();r=runblocks(g,arm,'cuda')
  idx=g[:12].reshape(-1,10,2);rot=np.stack([-idx[:,:,1],idx[:,:,0]],2).reshape(-1,20)
  e=float(abs(runblocks(rot,arm,'cuda')-r[:12,:,[1,0,2]]*np.array([1,1,-1])[None,None,:,None]).max())
  print(arm,r.shape,e,time.time()-start,flush=True);assert e<.001
  np.save(O/(arm+'.npy'),r);write(O/(arm+'.json'),dict(shape=r.shape,hash=sha(O/(arm+'.npy')),rotation=e,code=sha(O/'operators.py')))

