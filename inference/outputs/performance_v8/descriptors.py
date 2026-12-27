from multiscale import *
from torch import nn
def tokens(d):
 parts=[]
 for key in ['edge','dense','multi']:
  a=d[key];L=a.shape[-1]
  # Filter geometry moments in order, retaining the signed diagonal and mirror-even cross terms.
  u=a.transpose(0,2,1,3);c=u[:,2];pad=np.pad(c[:,:,:-1],((0,0),(0,0),(1,0)))
  cross=np.sqrt(np.maximum(0,np.abs(pad*c)))*np.sign(c*pad)
  v=np.stack([u[:,:2],u[:,[1,0]],abs(c[:,None]).repeat(2,1),cross[:,None].repeat(2,1)],3)
  # low-order and oscillatory content on a common grid
  j=np.linspace(0,L-1,80);i=j.astype(int);alpha=(j-i).astype('f')
  v=v[...,i]*(1-alpha)+v[...,np.minimum(i+1,L-1)]*alpha
  parts.append(v.reshape(len(a),2,a.shape[1],320))
 return np.concatenate(parts,2).astype('f')
