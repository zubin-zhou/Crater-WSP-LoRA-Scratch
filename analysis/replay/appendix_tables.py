"""Write appendix tables from independently replayable aggregates. Arguments: roots of P0 and P1, output folder."""
import csv,sys,json
from pathlib import Path
p0,p1,out=map(Path,sys.argv[1:4])
def rows(d,f):
 with (d/(f+'.csv')).open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
def idx(d,f,keys,cond=lambda x:True):
 dct={}
 for x in rows(d,f):
  if not cond(x):continue
  k=tuple(x[a] for a in keys.split())
  assert k not in dct
  dct[k]=x
 return dct
ef=idx(p0,'effects','region model contrast metric')
shared=idx(p0,'common','region model contrast',lambda x:x['size']=='all')
tr=idx(p1,'transitions','cut region model contrast',lambda x:x['group']=='upper')
bd=idx(p1,'bounds','cut region model contrast')
ez=idx(p1,'effects','cut region model contrast',lambda x:x['metric']=='minimum')
tables={k:[]for k in ('FLOW','BOUNDS','UPPER')}
log=[]
def add(k,prefix,fields):
 row=[];raw=[]
 for t in fields:
  l=tuple(float(v)for v in t)
  v=tuple(f'{v:.2f}' for v in l)
  if len(v)==1:cell=v[0]
  elif len(v)==2:cell='['+v[0]+','+v[1]+']'
  else:cell=v[0]+'\\,['+v[1]+','+v[2]+']'
  row.append('$'+cell+'$');raw.extend(l)
  log.extend([[k,'/'.join(prefix),v0,x]for v0,x in zip(v,l)])
 tables[k].append(' & '.join(prefix+row)+r'\\')
def get(q,keys):
 return tuple(q[k]for k in keys.split())
for a in ['A-M','P-A0']:
 if a!='A-M':tables['FLOW'].append(r'\midrule')
 for r in ('west','east'):
  for m in ('d3','momo'):
   k=r,m,a
   def val(metric):return get(ef[k+(metric,)],'estimate lo hi')
   add('FLOW',['$'+a.replace('A0','A_0')+'$',r.title(),'DINOv3'if m=='d3'else'MOMO'],[val(q)for q in ['correct','recovery','repair']]+[get(shared[k],'common_per_list'),val('delta_mae')])
for r in ('west','east'):
 for c in ('14.14','20','28.28'):
  f=[]
  for m in ('d3','momo','d3-momo'):
   k=c,r,m,'A-M';q=bd[k]
   f.extend([get(q,'default'),get(q,'minimum maximum'),get(ez[k],'lo')])
  add('BOUNDS',[r.title(),c],f)
  q=tr[c,r,'d3','A-M']
  add('UPPER',[r.title(),c,q['sites']],[get(q,t)for t in ['delta','minimum maximum','recovery','recovery_min recovery_max','repair','repair_min repair_max']])
  assert float(q['recovery_min'])>float(q['repair_max'])
assert len(log)==230
with (out/'new-tables.csv').open('w',encoding='utf8',newline='')as f:
 w=csv.writer(f);w.writerow(['panel','key','printed','raw']);w.writerows(log)
(out/'appendix-rows.json').write_text(json.dumps({k:'\n'.join(v)for k,v in tables.items()},indent=2),encoding='utf8')
