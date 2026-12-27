from scales import *
from stack8 import search
import csv

def branches():
    predictions={}
    info={}
    for path in sorted((WORK/'nets').glob('*.json')):
        meta=read(path)
        if meta['mode'] in ['robust','local','conv','attention']:continue
        tag=meta['tag']
        assert sha(path.with_suffix('.npy'))==meta['val'] and sha(path.with_suffix('.pt'))==meta['sha']
        values=np.load(path.with_suffix('.npy'))
        assert values.shape==(1337,2,13) and np.isfinite(values).all()
        predictions[tag]=clip(values.astype(complex))
        info[tag]=meta
    return info,predictions

def combine(predictions,mix):
    weights=np.array(mix['weights'])+1j*np.array(mix['imag'])
    np.testing.assert_allclose(weights.sum(-1),1,atol=1e-7)
    raw=sum(predictions[tag]*weights[None,None,:,j]for j,tag in enumerate(mix['keys']))
    return clip(raw)

def plan(lock):
    z,tr,s=validate()
    prior=np.load(V9/'val.npz')
    y=truth(z)[~tr,:,-13:]
    ref=prior[read(V9/'lock.json')['pick']]
    metadata,pred=branches()
    order=sorted(pred,key=lambda k:-score(y[s],pred[k][s]))
    for k in order:
        assert abs(score(y[s],pred[k][s])-metadata[k]['best'])<.00001
    print('top',[(k,round(score(y[s],pred[k][s]),6)) for k in order[:4]],flush=True)
    options={
        'all':order,
        'networks':[k for k in order if metadata[k]['mode']!='ridge'],
        'no_spatial':[k for k in order if metadata[k]['mode']!='spatial'],
        'best_eight':order[:8],
        'v9':order+['V9']
    }
    if any('focus64' in k for k in order):
        options['sharp']=[k for k in order if 'focus64' in k]
    pred['V9']=ref
    choices={}
    for kind,names in options.items():
        m=search(y[s],np.stack([pred[k][s] for k in names],axis=-1),prior['group'][s])
        m['keys']=names
        choices[kind]=m
        print(kind,m['params'],flush=True)
    chosen=max(choices,key=lambda k:choices[k]['params'][0])
    best=choices[chosen]
    if not lock:return
    assert not (WORK/'lock.json').exists()
    assert len(metadata)>=30 and any('focus64' in k for k in order)
    new=combine(pred,best)
    scores={}
    with (WORK/'validation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        rows=csv.writer(f)
        rows.writerow(['model','screen','confirm','all'])
        for key,v in {**pred,'V10':new}.items():
            scores[key]=[score(y[s],v[s]),score(y[~s],v[~s]),score(y,v)]
            rows.writerow([key,*scores[key]])
    assert scores['V10'][1]>scores['V9'][1]
    used={k:metadata[k]for k in best['keys']if k!='V9'}
    files=['scales.py','project.py','localfit.py','refine.py','resolve.py','tail.py','calibrate.py','coupled.py','choose.py','predict.py','nextfit.py','principal.py','tensorfit.py','interpolate.py']
    data=dict(selected=chosen,mix=best,models=used,cv={k:v['params'] for k,v in choices.items()},
              scores=scores,code={k:sha(WORK/k)for k in files},prior=sha(V9/'lock.json'),
              dataset=sha(P/'canonical_development.npz'),groups=[int(tr.sum()),int(s.sum()),int((~s).sum())])
    np.savez(WORK/'validation.npz',y=y,pred=new,screen=s,group=prior['group'],v9=ref)
    write(WORK/'lock.json',data)
    print('Frozen',chosen,'V10',scores['V10'],'V9',scores['V9'],flush=True)

if __name__=='__main__':
    plan('--lock' in sys.argv)

