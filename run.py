"""Run the released model. Extract data/ and weights/ next to this file as needed."""
from pathlib import Path
import argparse, sys, json, shutil, hashlib, subprocess
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('action',choices=['score','field-score','field','train','high','predict','replay','topology','verify','figures'])

p.add_argument('--work',type=Path,default=root/'runs')
p.add_argument('--input',type=Path);p.add_argument('--output',type=Path)
p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
p.add_argument('--trained',type=Path,help='V11 training work tree, e.g. runs/train')
p.add_argument('--check',action='store_true')
args=p.parse_args()
work=args.work.resolve()
if not __debug__:
    raise RuntimeError('Run Python without -O for numerical checks')
manifest=json.loads((root/'assets.json').read_text())
def asset(name):
    f=root/name
    if not f.is_file():
        archive='Training_Database.zip' if name.startswith('data/') else 'Pretrained_Weights.zip'
        raise FileNotFoundError(f'Extract {archive} into {root}. Missing {name}')
    with f.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=manifest[name]:
            raise ValueError('Checksum failed: '+name)
    return f

def prepare(mode,dest):
    if dest.exists():
        raise FileExistsError(f'{dest} exists. Choose a new --work directory.')
    prefix='weights/' if mode=='inference' else 'data/development/'
    if mode=='inference':
        names=[n[len(prefix):] for n in manifest if n.startswith(prefix)]
    else:
        manifest_path='outputs/spectral_v10/assets.json' if mode=='high' else 'outputs/fullband_v11/inputs.json'
        names=[n for n in json.loads((root/mode/manifest_path).read_text()) if n.endswith(('.npz','.npy'))]
    sources=[(asset(prefix+n),dest/n) for n in names]
    shutil.copytree(root/mode,dest,ignore=shutil.ignore_patterns('__pycache__'))
    for f,target in sources:
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target)
    if mode=='inference':
        for alias,original in json.loads((root/'weight_aliases.json').read_text()).items():
            (dest/alias).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(dest/original,dest/alias)

def launch(path,*a):
 subprocess.run([sys.executable,'-B','-X','utf8',str(path),*map(str,a)],check=True)
def run():
 a=args.action
 if a=='verify':
  for k in manifest:asset(k)
  print(len(manifest),'files verified')
 elif a in ('score','field-score'):
  launch(root/'evaluation/score.py',*([asset('data/Field_evaluation.npz')]if a=='field-score' else []))
 elif a=='figures':launch(root/'figures.py',asset('data/Field_evaluation.npz'),work/'figures')
 elif a=='field':
  launch(root/'field/train.py',asset('data/Field_training.npz'),work/'field',*(['--check']if args.check else []))
 elif a in ('train','high'):
  high=a=='high'
  dest=work/a
  prepare('high' if high else 'training',dest)
  launch(dest/('outputs/spectral_v10/train.py' if high else 'outputs/fullband_v11/rerun11.py'),*(['--check'] if args.check else []))
 elif a=='topology':
  if not args.input or not args.output:raise ValueError('Set --input and --output')
  launch(root/'evaluation/topology_check.py',args.input,args.output)
 else:
  import tempfile
  work.mkdir(parents=True,exist_ok=True)
  temp=tempfile.TemporaryDirectory(dir=work)
  model=Path(temp.name)/'model'
  prepare('inference',model)
  entry=model/'outputs/fullband_v11/predict11.py'
  if args.trained:
   trained=args.trained.resolve()/'outputs/fullband_v11'
   lock=json.loads((trained/'lock.json').read_text())
   for name in [*lock['code'],'lock.json',*['models/'+k+'.pt' for k in lock['models']]]:
    shutil.copyfile(trained/name,entry.parent/name)
  if a=='replay':
   import numpy as np
   d=np.load(root/'data/canonical_all.npz');tp=np.load(root/'data/topology_all.npz')
   keys=json.loads((root/'evaluation/topology_keys.json').read_text())
   ix=np.flatnonzero(d['split']==2)
   perm=np.random.default_rng(1191).permutation(len(ix))
   ids=np.r_[ix[perm],np.flatnonzero(d['split']==1)[:8]]
   source=work/'geometry_only.npz'
   np.savez(source,gene=d['gene'][ids],topology=np.column_stack([tp[k][ids] for k in keys]).astype('f'))
  else:source=args.input or model/'outputs/performance_v8/example.npz'
  dest=args.output or work/(a+'.npz')
  launch(entry,source,dest,'--device',args.device)
  temp.cleanup()
  print(dest)
  if a=='replay':
   out=np.load(dest);np.testing.assert_array_equal(out['frequency_GHz'],d['freqs'])
   pred=out['prediction'][:len(ix)][np.argsort(perm)]
   t=np.load(root/'data/test.npz')
   np.testing.assert_array_equal(t['row'],ix)
   y=np.stack([10**(d['a_'+k][ix].astype(float)/20)*np.exp(1j*np.deg2rad(d['p_'+k][ix].astype(float))) for k in 'xy'],1)
   print('Maximum deviation vs archived run',abs(pred-t['prediction']).max())
   print('Replay joint R2',1-((abs(pred-y)**2).sum()/(abs(y-y.mean())**2).sum()))
   np.savez(work/'test_ordered.npz',prediction=pred,row=ix,sample_id=d['sample_id'][ix])
if __name__=='__main__':run()
