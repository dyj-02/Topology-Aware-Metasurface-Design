import run8 as r
from operators import *
basekeys=r.keys;baseinputs=r.inputs
def keys(k):
 if k=='allnew':return ['A','B','C','E']
 if k=='offset':return ['A','C','E']
 return basekeys(k)
def inputs(k,src):
 if k in ['C','E','offset','allnew']:
  return np.concatenate([r.unpack(src[t])[:,:,:,:,:128] for t in keys(k)],2).reshape(len(src[keys(k)[0]]),2,-1,512)
 return baseinputs(k,src)
r.keys=keys;r.inputs=inputs
def launch(tags):
 z,tr,b=dev();y=truth(z);qual=np.load(O/'quality_dev.npy')
 assert sha(O/'quality_dev.npy')==read(O/'plan.json')['quality_dev']
 src={}
 for t in tags:
  for k in keys(t.split('_')[0]):
   if k not in src:
    path=O if k in ['A','B','C','E'] else V
    src[k]=np.load(path/(k+'.npy'),mmap_mode='r')
  r.fit(t,z,tr,b,src,y,qual)
if __name__=='__main__':launch(sys.argv[1:])

