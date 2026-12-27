from shape import *
# On the graph of neighboring metal pixels form directional moments using the periodic discrete gradient.
# Masks for the two directions differ. No excitation, material properties, or scattering spectra.
def lattice(m,K,s):
 n=m.shape[-1];d=m.device
 a=torch.fft.fftfreq(n,device=d);b=torch.fft.rfftfreq(n,device=d)
 y,x=torch.meshgrid(a,b,indexing='ij')
 dx=1-torch.exp((-2j*np.pi)*x);dy=1-torch.exp((-2j*np.pi)*y)
 r=(abs(dx)**2+abs(dy)**2).sqrt().clamp_min(1.e-6)
 weight=(r/(8**.5))**.98
 inv=torch.where(r>1.e-5,(2*np.pi/n)/r,0).clamp_max(1.)
 xx=weight*(dx.abs()/r)**2;yy=weight*(dy.abs()/r)**2
 xy=weight*dx.conj()*dy/r**2
 # Vary the relative weight of the lowest spatial orders.
 xx=(xx+s*(1-inv))/(1+s);yy=(yy+s*(1-inv))/(1+s);xy=xy/(1+s)
 v=torch.stack([m*torch.roll(m,-1,axis)for axis in (-1,-2)],1)[:,None]
 z=v*torch.eye(2,device=d)[None,:,:,None,None];prev=None;out=[]
 for j in range(K):
  u=z.mean((-2,-1));out.append(torch.stack([u[:,0,0],u[:,1,1],(u[:,0,1]+u[:,1,0])*.5],1))
  if j==K-1:break
  p,q=torch.fft.rfft2(z).unbind(2)
  w=torch.fft.irfft2(torch.stack((xx*p+xy*q,xy.conj()*p+yy*q),2),s=(n,n))
  h=z-2*v*w
  prev,z=z,h if j==0 else 2*h-prev
 return torch.stack(out,-1)
options={'edge':(48,96,(0,.009,.045,.12)),'dense':(96,144,(0,.0045,.0225,.06))}
@torch.inference_mode()
def generate(g,k,device):
 n,K,scales=options[k];out=[]
 for i in range(0,len(g),80):
  m=mask(g[i:i+80],n,True,1,device)
  out.append(torch.stack([lattice(m,K,u)for u in scales],1).cpu().numpy())
 a=np.concatenate(out);assert np.isfinite(a).all() and abs(a).max()<1.001
 return a
if __name__=='__main__':
 z,b=dev()
 for k in sys.argv[1:]:
  g=z['gene'];t=time.time();u=generate(g,k,'cuda')
  a=g[:16].reshape(-1,10,2);r=np.stack([-a[:,:,1],a[:,:,0]],2).reshape(-1,20)
  rot=generate(r,k,'cuda');err=float(abs(rot-u[:16,:,[1,0,2],:]*np.array([1,1,-1])[None,None,:,None]).max())
  print(k,err,time.time()-t,flush=True);assert err<.001
  dst=O/(k+'.npy');np.save(dst,u);write(O/(k+'.lock'),dict(sha=sha(dst),rotation_error=err,code=sha(O/'edges.py')))

