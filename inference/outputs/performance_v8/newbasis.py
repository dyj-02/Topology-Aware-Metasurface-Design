from operators import *
# Frequency-local scale windows and a finite zero mode. Shape descriptors only.
def kernel(n,d,tag):
 y,x=torch.meshgrid(torch.fft.fftfreq(n,device=d),torch.fft.rfftfreq(n,device=d),indexing='ij')
 dx=1-torch.exp(-2j*np.pi*x);dy=1-torch.exp(-2j*np.pi*y)
 r=(abs(dx)**2+abs(dy)**2).sqrt().clamp_min(1.e-6)
 q=r*n/(2*np.pi);zero=q<.5;q=q.clamp_min(1)
 # Smooth longitudinal/transverse balance across scale. The zero mode and sign enter the descriptor.
 f0=[.15,.23,.32,.42,.51,.57,.61,.645]
 u=torch.tensor(f0,device=d)[:,None,None]
 a=(q*q-u*u).sqrt();sq=q*q-4.3*u*u;h=sq.abs().clamp_min(1e-8).sqrt()
 c=torch.where(sq>0,h/torch.tanh(1.0472*h),h/torch.tan(1.0472*h))
 lg=a*sq/(sq+4.3*c*a);tr=-u*u/(a+c)
 dc=-u*torch.tan(u*1.0472*2.07364)/2.07364
 dc=dc.clamp(-.8,0)
 if tag=='C':
  lg[:,zero]=dc[:,0];tr[:,zero]=dc[:,0]
 else:
  lg[:,zero]=0;tr[:,zero]=0
 lo=torch.minimum(lg,tr).amin((-2,-1),keepdim=True)-.00025
 hi=torch.maximum(lg,tr).amax((-2,-1),keepdim=True)+.00025
 diff=(lg-tr)/(hi-lo)
 xx=(tr-lo)/(hi-lo)+diff*(dx.abs()/r)**2
 yy=(tr-lo)/(hi-lo)+diff*(dy.abs()/r)**2
 xy=diff*dx.conj()*dy/r**2
 return [z[None,:,None]for z in (xx,yy,xy)]
@torch.inference_mode()
def extra(g,tag,dev):
 n=48;K=128;xx,yy,xy=kernel(n,dev,tag);ans=[]
 for i in range(0,len(g),40):
  m=mask(g[i:i+40],n,True,4,dev)
  # Mesh adjacency: select physical pixel intersection or metal bridge at interface.
  if tag=='C':
   m=(m>=.5).float();v=torch.stack([m*torch.roll(m,-1,d)for d in [-1,-2]],1)
  else:
   v=torch.stack([((m+torch.roll(m,-1,d))>=1.125).float()for d in [-1,-2]],1)
  v=v[:,None,None];z=v*torch.eye(2,device=dev)[None,None,:,:,None,None]
  z=z.expand(-1,8,-1,-1,-1,-1).contiguous();prev=None;out=[]
  for j in range(K):
   b=(v*z).mean((-2,-1));out.append(torch.stack([b[:,:,0,0],b[:,:,1,1],.5*(b[:,:,0,1]+b[:, :,1,0])],2))
   if j==K-1:break
   p,q=torch.fft.rfft2(v*z).unbind(3)
   w=torch.fft.irfft2(torch.stack((xx*p+xy*q,xy.conj()*p+yy*q),3),s=(n,n))
   f=z-2*v*w;prev,z=z,f if j==0 else 2*f-prev
  ans.append(torch.stack(out,-1).cpu().numpy())
 a=np.concatenate(ans);assert np.isfinite(a).all() and abs(a).max()<1.01
 return a
if __name__=='__main__':
 z,tr,b=dev();g=z['gene']
 for arm in ['C','E']:
  start=time.time();r=extra(g,arm,'cuda');idx=g[:12].reshape(-1,10,2);rot=np.stack([-idx[:,:,1],idx[:,:,0]],2).reshape(-1,20)
  e=float(abs(extra(rot,arm,'cuda')-r[:12,:,[1,0,2]]*np.array([1,1,-1])[None,None,:,None]).max())
  assert e<.001
  print(arm,r.shape,e,time.time()-start,flush=True);np.save(O/(arm+'.npy'),r)
  write(O/(arm+'.json'),dict(shape=r.shape,hash=sha(O/(arm+'.npy')),rotation=e,code=sha(O/'newbasis.py')))

