from edges import *
# Incidence-weighted shape descriptors on multiple scales, using two different geometric connectivity criteria.
def spectrum(m,K,s,soft):
 n=m.shape[-1];dev=m.device
 y,x=torch.meshgrid(torch.fft.fftfreq(n,device=dev),torch.fft.rfftfreq(n,device=dev),indexing='ij')
 dx=1-torch.exp((-2j*np.pi)*x);dy=1-torch.exp((-2j*np.pi)*y)
 r=(abs(dx)**2+abs(dy)**2).sqrt().clamp_min(1.e-6)
 q=r*n/(2*np.pi)
 # suppress spatial Nyquist ringing, emphasize the first two harmonics
 v=q/((1+.1*q)*(n*.451/(1+.0451*n)))
 inv=torch.where(q>.5,1/q,0.).clamp_max(1.)
 if s>.12:inv=inv**2
 xx=(v*(dx.abs()/r)**2+s*(1-inv))/(1+s)
 yy=(v*(dy.abs()/r)**2+s*(1-inv))/(1+s)
 xy=v*(dx.conj()*dy/r**2)/(1+s)
 mask2=torch.stack([torch.minimum(m,torch.roll(m,-1,axis))for axis in (-1,-2)],1)[:,None]
 if soft:mask2=torch.where(mask2>=.26,mask2.sqrt(),0.)
 else:mask2=(mask2>=.5).float()
 z=mask2*torch.eye(2,device=dev)[None,:,:,None,None]
 prev=None;out=[]
 for j in range(K):
  u=(mask2*z).mean((-2,-1))
  out.append(torch.stack([u[:,0,0],u[:,1,1],(u[:,0,1]+u[:,1,0])*.5],1))
  if j==K-1:break
  p,t=torch.fft.rfft2(z*mask2).unbind(2)
  w=torch.fft.irfft2(torch.stack((xx*p+xy*t,xy.conj()*p+yy*t),2),s=(n,n))
  h=z-2*mask2*w
  prev,z=z,h if j==0 else 2*h-prev
 return torch.stack(out,-1)
@torch.inference_mode()
def multifeature(g,device):
 out=[]
 for i in range(0,len(g),72):
  m=mask(g[i:i+72],64,True,3,device)
  base=[spectrum(m,112,u,v) for u,v in [(0,False),(.032,False),(.09,False),(.20,False),(.032,True),(.09,True)]]
  out.append(torch.stack(base,1).cpu().numpy())
 ans=np.concatenate(out);assert np.isfinite(ans).all() and abs(ans).max()<1.01
 return ans
if __name__=='__main__':
 z,b=dev();t=time.time();g=z['gene'];a=multifeature(g,'cuda')
 r=g[:16].reshape(-1,10,2);x=np.stack([-r[:,:,1],r[:,:,0]],2).reshape(-1,20)
 err=float(abs(multifeature(x,'cuda')-a[:16,:,[1,0,2],:]*np.array([1,1,-1])[None,None,:,None]).max())
 print('max rotation discrepancy',err,time.time()-t,flush=True);assert err<.002
 dst=O/'multi.npy';np.save(dst,a);write(O/'multi.lock',dict(sha=sha(dst),rotation_error=err,code=sha(O/'multiscale.py')))

