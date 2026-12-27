"""Predict the two stored complex diagonal coefficients on 12-18 GHz."""
import argparse, subprocess, tempfile
from tail import WORK,V9,O,D,grid,features,prepare,fit,torch,np,sys,Path,read,sha,clip,frequencies
import calibrate, coupled, principal, tensorfit, interpolate
from choose import combine

def check():
    lock=read(WORK/'lock.json')
    assert sha(V9/'lock.json')==lock['prior']
    for key,value in lock['code'].items():
        assert sha(WORK/key)==value,key
    for k,meta in lock['models'].items():
        assert sha(WORK/'nets'/(k+'.pt'))==meta['sha'],k
    return lock

def previous(g,t,device):
    with tempfile.TemporaryDirectory() as directory:
        temp=Path(directory)
        np.savez(temp/'geometry.npz',gene=g,topology=t)
        subprocess.run([sys.executable,'-B','-X','utf8',str(V9/'predict9.py'),str(temp/'geometry.npz'),str(temp/'prediction.npz'),'--device',device],check=True)
        return np.load(temp/'prediction.npz')['prediction']

def geometric_features(gene,keys,device):
    blocks={}
    for key in keys:
        values=[]
        for start in range(0,len(gene),384):
            raw=features(gene[start:start+384],key,device)
            values.append(prepare(key,raw) if key in grid else fit.token(key,raw))
        blocks[key]=np.concatenate(values)
    return blocks

@torch.inference_mode()
def infer_branches(g,t,blocks,models,device):
    latent=None
    if any(m['mode']=='spatial' for m in models.values()):
        sys.path.insert(0,str(D))
        from features import Extract
        encoder=Extract(device)
        h=torch.cat([torch.stack(list(encoder.get(g[i:i+128],t[i:i+128])))[:,:,2816:].contiguous()
                     for i in range(0,len(g),128)],1)
        latent=coupled.reshape_h(h)
        del encoder
    pred={}
    for k,meta in models.items():
        params=torch.load(WORK/'nets'/(k+'.pt'),map_location='cpu',weights_only=True)
        values=np.stack([blocks[name]for name in meta['names']],axis=3)
        x,base=calibrate.arguments(values,params['coef'].numpy(),device)
        mode=meta['mode']
        if mode=='ridge':
            p=torch.view_as_complex(base.contiguous()).cpu().numpy()
        elif mode=='interpolate':
            args=interpolate.transform(values,params['coef'].numpy(),g,device)
            model=interpolate.Interpolator(*args[0].shape[-2:])
            model.load_state_dict(params['net'])
            p=principal.infer(model.to(device),args)
        elif mode in ('isotropic','square'):
            args=tensorfit.encode(values,params['coef'].numpy(),device)
            model=tensorfit.TensorReadout(args[1].shape[-1],mode)
            model.load_state_dict(params['net'])
            p=principal.infer(model.to(device),args)
        elif mode in ('frame','aligned'):
            args=principal.transform(values,params['coef'].numpy(),device)
            model=principal.Principal(args[0].shape[-1],mode)
            model.load_state_dict(params['net'])
            p=principal.infer(model.to(device),args)
        elif mode in ('spatial','global'):
            model=coupled.AdaptivePair(x.shape[-1],mode)
            model.load_state_dict(params['net'])
            p=coupled.predict(model.to(device),x,base,latent if mode=='spatial' else None)
        else:
            model=calibrate.Correction(x.shape[-1],mode)
            model.load_state_dict(params['net'])
            p=fit.predict(model.to(device),x,base)
        pred[k]=clip(p.astype(complex))
    return pred

def predict(gene,topology,device='cuda'):
    g=np.asarray(gene,dtype=np.float32)
    t=np.asarray(topology,dtype=np.float32)
    if g.ndim!=2 or len(g)==0 or g.shape[1]!=20 or t.shape!=(len(g),11) or not np.isfinite(g).all() or not np.isfinite(t).all():
        raise ValueError('Expected finite gene[N,20] and topology[N,11]')
    lock=check()
    preds={}
    if 'V9' in lock['mix']['keys']:
        preds['V9']=previous(g,t,device)
    keys=sorted({name for meta in lock['models'].values()for name in meta['names']})
    blocks=geometric_features(g,keys,device)
    preds.update(infer_branches(g,t,blocks,lock['models'],device))
    prediction=combine(preds,lock['mix'])
    assert prediction.shape==(len(g),2,13) and np.isfinite(prediction).all()
    return prediction

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    with np.load(args.input,allow_pickle=False)as data:
        if set(data.files)!={'gene','topology'}:
            raise ValueError('input must contain gene and topology only')
        out=predict(data['gene'],data['topology'],args.device)
    np.savez(args.output,prediction=out,frequency_GHz=frequencies)

