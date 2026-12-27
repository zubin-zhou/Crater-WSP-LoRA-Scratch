import json,csv,math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.integrate import quad
G=Path(__file__).resolve().parent
B=G.parent/'more'
def read(name):return json.loads((B/name).read_bytes())
g={i:read('graph'+i+'.json')['items'] for i in ['25','20']}
geo=read('geometry.json');refs=read('ref.json')
area={}
for r in geo:
 R=3396.;t=20/R
 vals=[]
 for north,width in geo[r]['bands']:
  a=math.radians(north-1)+t;b=math.radians(north)-t
  vals.append(quad(lambda y:(math.radians(width)-2*math.asin(math.sin(t)/math.cos(y)))*math.cos(y)*R*R,a,b)[0])
 area[r]=sum(vals)
for x in csv.DictReader((G/'density.csv').open()):
 assert abs(float(x['km2'])-area[x['region']])<.001
 assert float(x['overflow_max'])==0
n=0
for row in csv.DictReader((G/'lists.csv').open()):
 tol,r,arm,i,s,v=list(row.values())[:6]
 e=g[tol][f'd3.{i}.{s}.{arm}.{r}']['views'][int(v)]
 idx,j=np.array(e['edges']).T
 ids,ip=np.unique(idx,return_inverse=True);sites,jp=np.unique(j,return_inverse=True)
 cand=10+np.array(e['template'])[idx]*70/26
 true=np.array(refs[r]['diameter'])[j]
 ok=(np.array(geo[r]['max_diameter'])[j]>=40)&(true>=10)&(true<40)
 selected=set(map(tuple,e['chosen']))
 isref=np.array([(i,k) in selected for i,k in e['edges']])
 assert isref.sum()==len(selected)
 C=np.zeros((len(ids),len(sites)),np.int64);mx=1+min(C.shape)
 for name,y in [('small',cand<20),('large',(cand>=20)&(cand<40)),('correct',(cand<40)&((cand<20)==(true<20))),('inrange',cand<40),('overflow',cand>=40)]:
  u=(y&ok).astype(int)
  assert int(row[name])==sum(u[isref])
  for sign,suffix in [(1,'_max'),(-1,'_min')]:
   C[ip,jp]=mx+sign*u
   a,b=linear_sum_assignment(C,maximize=True)
   assert (C[a,b]>0).sum()==len(selected)
   assert int(row[name+suffix])==sign*(C[a,b].sum()-mx*len(selected))
   n+=1
assert n==3200
print('passed',n,area)
