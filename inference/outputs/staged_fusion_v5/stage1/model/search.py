"""Geometry-only design ranking utilities. Inputs here are always predictions generated from the geometry."""
import numpy as np
def band_index(frequency,low=12.,high=18.):
 grid=np.asarray(frequency);ii=np.flatnonzero((grid>=low)&(grid<=high))
 if not len(ii):raise ValueError('Band must include at least one supported frequency.')
 return ii
def concentration(shape,k=26):
 z=shape.reshape(len(shape),shape.shape[1],-1).astype(float)
 if not 0<k<z.shape[-1]:raise ValueError('Invalid number of grid sites')
 z=np.exp(z-z.max(-1,keepdims=True))
 return np.partition(z,-k,axis=-1)[:,:,-k:].sum(-1)/z.sum(-1)
def rank_field(shape,frequency,low=12.,high=18.,k=26):
 v=concentration(shape,k)[:,band_index(frequency,low,high)].mean(1);return np.argsort(-v),v
def rank_partners(prediction,indices,references,channel,low=12.,high=18.,frequency=np.arange(2.,18.01,.5)):
 # min over |u|=1 of |a-u|^2 + |b+u|^2. Per-frequency minimum, then average over the band.
 # This single-unit proxy is not an array simulation.
 f=band_index(frequency,low,high);v=prediction[:,channel,f]
 r=v[references];z=v[indices]
 out=[]
 for j in range(0,len(r),96):
  p=r[j:j+96,None,:];out.append((abs(p)**2+abs(z)**2+2-2*abs(p-z)).mean(-1))
 cost=np.concatenate(out);cost[np.asarray(references)[:,None]==np.asarray(indices)[None,:]]=np.inf
 return np.asarray(indices)[np.argsort(cost,axis=1)],cost

