import sys,os
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'performance_v8'))
import bridge as b
from operators import *
new=['offset_guided_13_all_73','A_space_13_all_73','joint_space_13_all_73']
control=[s.replace('_13_','_33_') for s in new]
old=['A_none_13_all_73','joint_none_13_all_73','offset_axes_13_all_73']
def run():
 assert not (H/'lock.json').exists()
 z,tr,sel=dev();plan=read(O/'plan.json')
 assert sha(P/'canonical_development.npz')==plan['dev']
 np.testing.assert_array_equal(z['freqs'][-13:],np.arange(12.,18.1,.5))
 for f,h in read(O/'lock.json')['code'].items():assert sha(O/f)==h
 for k in 'ABCE':assert read(O/(k+'.json'))['hash']==sha(O/(k+'.npy'))
 assert sha(D/'dev_features.npy')==read(D/'features.lock')['features']
 ix=np.load(D/'index.npz')
 for k in ['gene','sample_id','split_group','split','physical_sha256','units']:np.testing.assert_array_equal(ix[k],z[k])
 pr=dict(main='12-18 GHz 13 contiguous frequencies, two channels. Selection on 678 grouped 5-fold. Confirm on 659. Full-band retained outside interval. No screening.',dev=plan['dev'],v8=sha(O/'lock.json'),baseline=sha(O/'validation.npz'),train=new,controls=control,prior13=old,choose='Compare guided 13, all 13 and V8+13. Compare with V8 on 659 before historical replay. Keep V8 if confirm gain <=0.',training=sha(H/'fit9.py'))
 write(H/'plan.json',pr)
 import fit9 as m
 m.O=H;m.keys=b.keys;m.inputs=b.inputs
 src={k:np.load(O/(k+'.npy'),mmap_mode='r')for k in 'ABCE'}
 for tag in new+control:
  m.fit(tag,z,tr,sel,src,truth(z),np.ones(len(tr),bool))
if __name__=='__main__':run()

