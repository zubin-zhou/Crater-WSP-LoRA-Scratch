"""All attainable absolute errors under independent maximum assignments, in percentage points."""
from pathlib import Path
from fractions import Fraction as R
import csv, runpy,math
base=Path(__file__).resolve().parent
ctx=runpy.run_path(str(base/'audit.py'))
ref=R(31,106);unit=R(100)
fields=['aggregation','share_A','share_V','absA_min','absA_max','absV_min','absV_max','gap','gap_min','gap_max','nA','nV']
def shares(code,arm):
 ix={'contrast':(0,),'vote':(1,)}.get(code,(0,1))
 parts=[(row,poss) for (t,r,a,z,k,j),(row,poss)in ctx['possibilities'].items() if t==25 and r=='east' and a==arm and j in ix]
 assert len(parts)==len(ix)*10
 if code=='list':
  x={R(0)}
  for row,ps in parts:
   x={a+b for a in x for b in {R(int(q[2]),int(q[0])) for q in ps}}
  refpoint=sum(R(row['pred_large'],row['hits']) for row,_ in parts)/len(parts)
  opts={q/len(parts) for q in x}
 else:
  x={(0,0)}
  for row,ps in parts:x={(n+int(q[0]),m+int(q[2]))for n,m in x for q in ps}
  refpoint=R(sum(row['pred_large'] for row,_ in parts),sum(row['hits'] for row,_ in parts))
  opts={R(m,n)for n,m in x}
 assert refpoint in opts
 gaps=[abs(z-ref)*unit for z in opts]
 return refpoint*unit,abs(refpoint-ref)*unit,min(gaps),max(gaps),len(opts)
with (base/'ordering.csv').open('w',encoding='utf-8',newline='')as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(fields)
 for key in ('contrast','vote','list','pooled'):
  a,ea,l,h,na=shares(key,'A')
  b,eb,L,H,nb=shares(key,'V')
  result=[key]+[f'{float(i):.10f}'for i in (a,b,l,h,L,H,ea-eb,l-H,h-L)]+[na,nb]
  print(result);w.writerow(result)
  if key!='list':
   u=next(q for q in ctx['comparison'] if q['tol']==25 and q['region']=='east'and q['pair']=='A-V'and q['detector']==key)
   assert abs(float(l-H)-u['min_diff'])<1e-7 and abs(float(h-L)-u['max_diff'])<1e-7
  assert (l-H<0<h-L) if key=='pooled' else (h-L<0)
