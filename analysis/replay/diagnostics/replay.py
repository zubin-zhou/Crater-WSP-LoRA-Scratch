"""Run locally in a writable copy. No network or GPU."""
from pathlib import Path
import csv,sys,subprocess,json,hashlib,math
D=Path(__file__).resolve().parent
assert __debug__
for n,h in json.loads((D/'pinned.json').read_bytes()).items():
 assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h
for n in ('audit.py','verify.py'):
 subprocess.run([sys.executable,'-I','-B',n],cwd=D,check=True)
def equal(x,y):
 if x==y:return True
 try:return math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-10)
 except ValueError:return False
for f in sorted((D/'expected').glob('*.csv')):
 def data(f):return list(csv.reader(f.read_text(encoding='utf8').splitlines()))
 x=data(f);y=data(D/f.name)
 assert len(x)==len(y)
 for p,q in zip(x,y):
  assert len(p)==len(q) and all(equal(i,j)for i,j in zip(p,q)),(p,q)
 print(f.name,len(x)-1)
print('Verified.')