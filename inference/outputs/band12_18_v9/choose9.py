from train9 import *
from stack8 import *
def apply(ps,m):
 w=np.array(m['weights'])+1j*np.array(m['imag'])
 return clip(sum(ps[k][:,:,-13:]*w[:,j] for j,k in enumerate(m['names'])))
if __name__=='__main__':
 z,tr,s=dev();p=read(H/'plan.json')
 assert sha(O/'lock.json')==p['v8'] and sha(O/'validation.npz')==p['baseline']
 v=np.load(O/'validation.npz');prior=read(O/'lock.json')['mix']['hi']
 group=v['group'];y=v['truth'][:,:,-13:];base=v['pred'][:,:,-13:]
 np.testing.assert_array_equal(s,v['screen'])
 np.testing.assert_allclose(y,truth(z)[~tr,:,-13:])
 ps={'v6':v['v6'][:,:,-13:]};ck={}
 for tag in prior['names'][1:]+new+['matched_'+t for t in control]:
  f=(H if tag in new or tag.startswith('matched_') else O)/'models'/tag.removeprefix('matched_')
  meta=read(f.with_suffix('.json'))
  assert sha(f.with_suffix('.npy'))==meta['prediction'] and sha(f.with_suffix('.pt'))==meta['sha']
  ps[tag]=np.load(f.with_suffix('.npy')).astype(complex)[:,:,-13:]
  if tag in new or tag.startswith('matched_'):ck[tag]=meta['sha']
 np.testing.assert_allclose(apply(ps,prior),base,atol=1e-8)
 candidates={'guided':new,'specialist':new+old,'combined':prior['names']+new}
 options={}
 for k,tags in candidates.items():
  m=search(y[s],np.stack([ps[n][s]for n in tags],-1),group[s])
  m['names']=tags;options[k]=m
 pure=max(['guided','specialist'],key=lambda k:options[k]['params'][0])
 pick=max(options,key=lambda k:options[k]['params'][0])
 pred={k:apply(ps,m) for k,m in options.items()}
 pred.update({tag:ps[tag]for tag in new+['matched_'+t for t in control]});pred['V8']=base
 def assess(a):return [score(y[b],a[b])for b in [s,~s,np.ones(len(s),bool)]]
 scores={k:assess(a)for k,a in pred.items()}
 if scores[pick][1]<=scores['V8'][1]:pick='V8'
 lock=dict(plan=sha(H/'plan.json'),prior=p['v8'],models=ck,options=options,pure=pure,pick=pick,scores=scores,code={k:sha(H/k)for k in ['choose9.py','train9.py','fit9.py','predict9.py']})
 assert not (H/'lock.json').exists()
 write(H/'lock.json',lock)
 np.savez(H/'val.npz',**pred,truth=y,group=group,screen=s)
 print('pick',pick,pure);print({k:t['params'] for k,t in options.items()})
 for k,a in scores.items():print(k,np.round(a,6))

