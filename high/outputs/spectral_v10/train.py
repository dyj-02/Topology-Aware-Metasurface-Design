"""Reproduce the development comparison using the released frozen geometry features."""
from pathlib import Path
import sys,subprocess,json,hashlib
work=Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(work/(script+'.py')),*args],check=True)

def check():
    for path,expected in json.loads((work/'assets.json').read_text(encoding='utf8')).items():
        with (work.parents[1]/path).open('rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:
            raise ValueError('Checksum mismatch '+path)
    from scales import validate
    z,tr,s=validate()
    print('Training, selection and confirmation',tr.sum(),s.sum(),(~s).sum(),flush=True)

if __name__=='__main__':
    check()
    if '--check' in sys.argv:raise SystemExit
    if (work/'lock.json').exists() or (work/'nets').exists():
        raise RuntimeError('Use a fresh extraction of the training package.')
    (work/'nets').mkdir()
    first='long48-plus48-local-deep'
    second='focus-long48-plus48-local-deep'
    third='focus64-focus-long48-plus48-deep'
    run('calibrate','long48','long48-local-fine-deep','long48-plus48',first)
    run('coupled',first)
    run('nextfit',second)
    run('principal',second)
    run('tensorfit',second)
    run('nextfit',third,'focus64-focus')
    run('principal',third)
    run('tensorfit',third)
    run('interpolate',second,third)
    run('choose','--lock')

