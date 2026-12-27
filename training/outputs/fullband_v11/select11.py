from learn11 import *
import csv

def merge(outputs,m):
    weights=np.asarray(m['weights'])+1j*np.asarray(m['imag'])
    np.testing.assert_allclose(weights.sum(1),1,atol=1e-9)
    low=sum(outputs[k]*weights[:,i] for i,k in enumerate(m['names']))
    return clip(low)

def select(freeze):
    z,tr,s,y,old=development()
    group=z['split_group'][~tr]
    valid=y[~tr]
    pred={'old':old[:,:,:20]}
    metadata={}
    for f in sorted((W/'models').glob('*.json')):
        meta=read(f)
        assert sha(f.with_suffix('.pt'))==meta['net'] and sha(f.with_suffix('.npy'))==meta['pred']
        pred[f.stem]=clip(np.load(f.with_suffix('.npy')))
        assert abs(score(valid[s,:,:20],pred[f.stem][s])-meta['best'])<1.e-6  # CUDA batch shapes differ for 678 and 1337 rows
        metadata[f.stem]=meta
    keys=sorted(metadata,key=lambda k:-metadata[k]['best'])
    groups={'all':['old']+keys,'standalone':keys,'interleaved':['old']+[k for k in keys if 'interleaved' in k]}
    if any('fine' in k for k in keys):
        groups['fine']=['old']+[k for k in keys if 'fine' in k]
    trials={}
    for kind,names in groups.items():
        a=np.stack([pred[k][s] for k in names],-1)
        trials[kind]=search(valid[s,:,:20],a,group[s])
        trials[kind]['names']=names
    winner=max(trials,key=lambda k:trials[k]['params'][0])
    mix=trials[winner]
    out=old.copy()
    out[:,:,:20]=merge(pred,mix)
    print('screen',score(valid[s],old[s]),score(valid[s],out[s]),'winner',winner,flush=True)
    print('low cv',{k:round(v['params'][0],6)for k,v in trials.items()},flush=True)
    if not freeze:return
    assert len(metadata)==12 and not (W/'lock.json').exists()
    records=[]
    for name,idx in [('screen',s),('confirm',~s),('all',np.ones_like(s))]:
        for label,p in [('old',old),('new',out)]:
            records.append(dict(subset=name,model=label,n=int(idx.sum()),full=score(valid[idx],p[idx]),low=score(valid[idx,:,:20],p[idx,:,:20]),high=score(valid[idx,:,20:],p[idx,:,20:])))
    print(records[2:4])
    assert records[3]['full']>max(.80,records[2]['full'])
    files=['learn11.py','geometry11.py','select11.py','predict11.py']
    write(W/'lock.json',dict(choice=winner,mix=mix,cv={k:v['params']for k,v in trials.items()},
        models={k:metadata[k]for k in mix['names']if k!='old'},reports=records,
        code={f:sha(W/f)for f in files},v10=sha(V10/'lock.json'),v8=sha(V8/'lock.json'),
        dev=sha(DB/'canonical_development.npz'),v10val=sha(V10/'validation.npz'),v8val=sha(V8/'validation.npz')))
    np.savez(W/'validation.npz',pred=out,old=old,truth=valid,group=group,screen=s)
    with (W/'validation.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
if __name__=='__main__':select('--freeze' in sys.argv)

