"""Run in a temporary copy via python reproduce.py --full."""
from pathlib import Path
import subprocess,sys,hashlib
root=Path(__file__).resolve().parent
def run(script,*args):
 subprocess.run([sys.executable,'-I','-B',script,*args],cwd=root,check=True)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
if not __debug__:raise RuntimeError('Enable assertions')
run('replay/replay_all.py','--examples')
run('more/ordering.py')
run('review245/audit.py')
run('refit/replay.py')
run('paired/replay.py')
run('caps.py')
run('verify42.py')
run('area/check.py')
run('area/verify.py')
run('validate43.py')
run('survey/verify.py')
