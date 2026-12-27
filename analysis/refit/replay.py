from pathlib import Path
import csv,subprocess,sys,math,json,hashlib
D=Path(__file__).resolve().parent
assert __debug__
for f,h in json.loads((D/'manifest.json').read_bytes()).items():
 assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
for name in ['stats','evidence','verify']:
 subprocess.run([sys.executable,str(D/(name+'.py'))],cwd=D,check=True)
n=0
for ref in sorted((D/'expected').glob('*.csv')):
 def parse(f):return list(csv.reader(f.read_text(encoding='utf-8-sig').splitlines()))
 x,y=parse(ref),parse(D/ref.name)
 assert len(x)==len(y)
 for i,(a,b)in enumerate(zip(x,y)):
  assert len(a)==len(b)
  for j,(s,t)in enumerate(zip(a,b)):
   n+=1
   if s!=t:assert math.isclose(float(s),float(t),rel_tol=1.e-9,abs_tol=1.e-7),(ref,i,j,s,t)
 print(ref.name,len(x)-1)
print('PASS',n,'CSV fields including headers')
