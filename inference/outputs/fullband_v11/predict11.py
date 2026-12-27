"""Full-band CLI. Input arrays: gene[N,20] and topology[N,11]."""
import argparse,subprocess,tempfile
from select11 import *
def verify_model():
    lock=read(W/'lock.json')
    assert sha(V10/'lock.json')==lock['v10'] and sha(V8/'lock.json')==lock['v8']
    for name,expected in lock['code'].items():
        if sha(W/name)!=expected:raise ValueError('Source hash mismatch: '+name)
    for tag,meta in lock['models'].items():
        if sha(W/'models'/(tag+'.pt'))!=meta['net']:raise ValueError('Incorrect checkpoint: '+tag)
    return lock

def run_base(g,t,device,need_old):
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        np.savez(d/'in.npz',gene=g,topology=t)
        def previous(script,freq):
            subprocess.run([sys.executable,'-B','-X','utf8',str(script),str(d/'in.npz'),str(d/'out.npz'),'--device',device],check=True)
            with np.load(d/'out.npz') as data:
                np.testing.assert_array_equal(data['frequency_GHz'],freq)
                return data['prediction']
        top=previous(V10/'predict.py',np.arange(12.,18.01,.5))
        low=previous(V8/'predict8.py',np.arange(2.,18.01,.5))[:,:,:20] if need_old else None
        return low,top

def new_outputs(g,device,lock):
    blocks={}
    for name in sorted({k for meta in lock['models'].values() for k in meta['names']}):
        blocks[name]=features(g,name,device,progress=len(g)>128)
    predictions={}
    for tag,meta in lock['models'].items():
        state=torch.load(W/'models'/(tag+'.pt'),map_location='cpu',weights_only=True)
        values=np.concatenate([blocks[n] for n in meta['names']],-1)
        x,base=transform(values,state['coef'].numpy(),device)
        net=Calibrator(x.shape[-1],meta['mode'])
        net.load_state_dict(state['net'])
        predictions[tag]=clip(infer(net.to(device),x,base))
    return predictions

def predict(gene,topology,device):
    g=np.asarray(gene,dtype='f')
    t=np.asarray(topology,dtype='f')
    if g.ndim!=2 or len(g)==0 or g.shape[1]!=20 or t.shape!=(len(g),11) or not np.isfinite(g).all() or not np.isfinite(t).all():
        raise ValueError('Expected finite gene[N,20] and topology[N,11]')
    lock=verify_model()
    low,high=run_base(g,t,device,'old' in lock['mix']['names'])
    pred=new_outputs(g,device,lock)
    if low is not None:pred['old']=low
    result=np.concatenate([merge(pred,lock['mix']),high],axis=2)
    assert result.shape==(len(g),2,33) and np.isfinite(result).all()
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available()else 'cpu')
    args=parser.parse_args()
    with np.load(args.input,allow_pickle=False)as data:
        if set(data.files)!={'gene','topology'}:raise ValueError('Only gene and topology arrays are accepted.')
        result=predict(data['gene'],data['topology'],args.device)
    np.savez(args.output,prediction=result,frequency_GHz=np.arange(2.,18.01,.5))

