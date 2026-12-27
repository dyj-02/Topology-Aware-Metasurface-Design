"""Train the V11 extension from the supplied development-only inputs."""
from pathlib import Path
import hashlib,json,subprocess,sys
work=Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(work/script),*args],check=True)

if __name__=='__main__':
    for filename,digest in json.loads((work/'inputs.json').read_text(encoding='utf8')).items():
        with (work.parents[1]/filename).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError(filename)
    from geometry11 import development
    z,tr,s,y,old=development()
    print('Training, selection and confirmation',tr.sum(),s.sum(),(~s).sum(),flush=True)
    if '--check' in sys.argv:raise SystemExit
    if (work/'models').exists() or (work/'lock.json').exists():raise RuntimeError('Use a fresh training directory')
    run('learn11.py','main-coarse','main','fine-main','fine-main-coarse')
    run('select11.py','--freeze')

