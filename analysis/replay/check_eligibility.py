import json,runpy
from pathlib import Path
D=Path(__file__).resolve().parent
from itertools import product
lib=runpy.run_path(str(D/'audit_matches.py'))
ref=json.loads((D/'tolerance/ref.json').read_bytes())
import numpy as np
grid=np.linspace(10,80,27)
count=0
for r in ['west','east']:
 d=ref[r]['diameter'];ok=ref[r]['complete'];n=len(d)
 for t in ['25','20']:
  eligible=lib['crossing_sites'](d,ok,grid,20,int(t)/100)
  full=set(j for j in range(n) if d[j]>=20 and ok[j])
  data=json.loads((D/('tolerance/graph'+t+'.json')).read_bytes())['items']
  with np.load(D/('tolerance/blocks'+t+'.npz'),allow_pickle=False)as expected:
   for col,keep in [(1,full),(2,eligible),(5,lib['crossing_sites'](d,ok,grid,20,.25)-lib['crossing_sites'](d,ok,grid,20,.2))]:
    assert set(np.where(expected[r+'/ids'][col])[0])==keep
    ans=np.zeros((4,2),int)
    for z,q,k in product(range(5),range(2),range(2)):
     aa=[]
     for u in ('M','A'):
      entry=data[f'd3.{z}.{q}.{u}.{r}']['views'][k]
      raw={(i,p):int((d[i]>=20)==(grid[entry['template'][p]]>=20)) for p,i in entry['edges']}
      aa.append(lib['eligible_edges'](raw,keep))
     out=lib['paired'](n,keep,*aa)
     ans+=np.array([out[c] for c in ['gain','recovery','correction','balance']])
     count+=1
    assert np.array_equal(ans,expected[r+'/metrics/A-M'][:,:,col,:,1:].sum((0,1)))
print('Generic solver agrees on',count,'paired list / subgroup evaluations.')
