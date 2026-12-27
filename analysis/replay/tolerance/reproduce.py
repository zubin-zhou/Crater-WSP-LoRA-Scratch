"""Offline comparison from compressed feasibility graphs. No original masks required."""
from pathlib import Path
import hashlib,sys,tempfile,csv,json,subprocess,shutil,math
import numpy as np
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Keep assertions enabled.')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def equal(a,b):
 if a==b:return True
 try:return math.isclose(float(a),float(b),abs_tol=1.e-10,rel_tol=1.e-10)
 except ValueError:return False
manifest=json.loads((D/'manifest.json').read_bytes())
for n,h in manifest['files'].items():
 assert Path(n).name==n and sha(D/n)==h,n
def csvrows(f):
 with f.open(encoding='utf-8',newline='')as h:return list(csv.reader(h))
results={}
with tempfile.TemporaryDirectory(prefix='ai4ps237_')as tmp:
 t=Path(tmp)
 for n in ('ref.json','graph25.json','graph20.json','solve.py','verify.py','trace.py','statistics.py'):shutil.copyfile(D/n,t/n)
 for cmd in (['solve.py','25'],['solve.py','20'],['verify.py'],['statistics.py'],['trace.py']):
  a=subprocess.check_output([sys.executable,'-I','-B',*cmd],cwd=t)
  results[' '.join(cmd)]=json.loads(a)
 for x in ['25','20']:
  n='blocks'+x+'.npz'
  with np.load(t/n,allow_pickle=False)as a,np.load(D/n,allow_pickle=False)as b:
   assert set(a.files)==set(b.files)and all(np.array_equal(a[k],b[k]) for k in b.files),n
 tables={k for k in manifest['files']if k.endswith('.csv')}
 assert tables=={f.name for f in t.glob('*.csv')}
 for n in sorted(tables):
  a=csvrows(t/n);b=csvrows(D/n)
  assert len(a)==len(b) and all(len(p)==len(q) and all(equal(v,w)for v,w in zip(p,q))for p,q in zip(a,b)),n
 results['csv']=len(tables);results['same_csv_hashes']=sum(sha(t/n)==sha(D/n)for n in tables)
 results['blocks']=2;results['verified']=True
print(json.dumps(results))
