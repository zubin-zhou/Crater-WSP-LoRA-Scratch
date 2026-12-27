"""One command statistical replay for the crater count manuscript."""
import sys,subprocess,csv,hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions must be enabled')
def run(script,*args):
 subprocess.run([sys.executable,'-I','-B',str(base/script),*map(str,args)],cwd=base,check=True)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for n,h in json.loads((base/'checksums.json').read_bytes()).items():
 assert digest(base/n)==h,n
run('replay.py')
for label,names in [('paired',['statistics233.py','verify_results.py']),('bounds',['statistics234.py','verify.py'])]:
 for n in names:run(label+'/'+n)
run('appendix_tables.py',base/'paired',base/'bounds',base)
new=list(csv.reader((base/'new-tables.csv').open(encoding='utf8')))[1:]
stored=list(csv.reader((base/'printed-appendix.csv').open(encoding='utf8')))[1:]
assert len(new)==len(stored)==230
for a,b in zip(new,stored):
 assert a[:3]==b[:3] and abs(float(a[3])-float(b[3]))<1e-8,(a,b)
def rows(k):return list(csv.DictReader((base/k).open(encoding='utf8')))
primary={x['key']:float(x['v1'])for x in rows('recomputed.csv')}
bounds={(x['region'],x['model'],x['contrast']):x for x in rows('bounds/bounds.csv')if x['cut']=='20'}
f=[q for q in rows('paired/effects.csv')if q['metric']=='correct']
for q in f:
 k=q['region'],q['model'],q['contrast']
 assert abs(float(q['estimate'])-float(bounds[k]['default']))<1e-8
 key='/'.join(('correct',*k[:2],'all',k[2]))
 if key in primary:assert abs(float(q['estimate'])-primary[key])<1e-8
assert len(f)==46
print('Verified 230 appendix cells and 46 shared point estimates.')
if '--examples' in sys.argv:run('check_matches.py')

run('stages/recheck.py')
run('tolerance/reproduce.py')
run('check36.py')
run('check_eligibility.py')
run('diagnostics/replay.py')
run('tables37.py')
print('v37 replay complete.')
