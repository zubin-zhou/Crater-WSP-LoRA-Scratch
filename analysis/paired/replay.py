from pathlib import Path
import numpy as np,sys,hashlib,json,subprocess,csv,math
d=Path(__file__).resolve().parent
assert __debug__
for k,h in json.loads((d/'manifest.json').read_bytes()).items():
 assert hashlib.sha256((d/k).read_bytes()).hexdigest()==h,k
def equal(a,b):
 if a==b:return True
 try:return math.isclose(float(a),float(b),abs_tol=1.e-7,rel_tol=1.e-9)
 except ValueError:return False
n=0;t=0
for folder in ['P0','P1']:
 q=d/folder
 for file in ['summary.py','verify.py']:subprocess.run([sys.executable,'-B',file],cwd=q,check=True)
 for ref in sorted((q/'expected').glob('*.csv')):
  def table(p):return list(csv.reader(p.read_text(encoding='utf-8-sig').splitlines()))
  a,b=table(ref),table(q/ref.name)
  assert len(a)==len(b)and all(len(x)==len(y)and all(equal(v,w)for v,w in zip(x,y))for x,y in zip(a,b)),ref
  n+=sum(map(len,a));t+=1
  print(folder,ref.name,len(a)-1)
print('PASS',t,'CSV files',n,'fields including headers',np.__version__)
