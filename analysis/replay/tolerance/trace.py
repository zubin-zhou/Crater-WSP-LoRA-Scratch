"""Follow the very same pairs at both settings. Extra descriptive check after seeing the aggregates."""
from pathlib import Path
import json,csv,itertools
import numpy as np
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Keep assertions enabled")
geo=json.loads((D/'ref.json').read_bytes())
graphs={v:json.loads((D/('graph'+v+'.json')).read_bytes())['items']for v in ('25','20')}
tpl=np.linspace(10,80,27)
def decode(gr,i):
 a=dict((j,p)for p,j in gr['chosen'])
 if i not in a:return 'U',''
 diam=tpl[gr['template'][a[i]]]
 return ('X'if diam<20 else 'C'),float(diam)
def event(s):return {'UC':'R+','CU':'R-','XC':'C+','CX':'C-'}.get(s,'0')
results=[];summary={}
for r,g in geo.items():
 d=np.array(g['diameter']);ok=np.array(g['complete'])
 m=ok&(d>=20)
 for op in ['25','20']:
  k=m&(d*(1-int(op)/100)<=tpl[3]);assert np.array_equal(k,np.load(D/('blocks'+op+'.npz'))[r+'/ids'][2])
 changed=m&(d*.75<=tpl[3])&(d*.80>tpl[3])
 assert int(changed.sum())==(2 if r=='east'else 6)
 for j in np.where(changed)[0]:
  for z,q,k in itertools.product(range(5),range(2),range(2)):
   row=dict(region=r,site=j,diameter=d[j],band=g['band'][j],draw=z,split=q,detector=k)
   for t,gr in graphs.items():
    states=''
    for u in ['M','A']:
     entry=gr[f'd3.{z}.{q}.{u}.{r}']['views'][k]
     st,diam=decode(entry,j);row[t+u]=st;row[t+u+'_km']=diam;states+=st
     if st=='X':assert t=='25' and abs(diam-tpl[3])<1.e-8 and abs(diam-d[j])>d[j]*.2
    row[t+'event']=event(states)
   results.append(row)
 s=[x for x in results if x['region']==r]
 n=lambda a,b:sum(x['25event']==a and x['20event']==b for x in s)
 summary[r]=dict(n=int(changed.sum()),events=len(s),Cplus_to_Rplus=n('C+','R+'),Cminus_to_Rminus=n('C-','R-'),changed_correct=sum((x['25'+u]=='C')!=(x['20'+u]=='C')for x in s for u in ('A','M')))
 s0=np.load(D/'blocks25.npz');s1=np.load(D/'blocks20.npz')
 for key,i in [('upper',1),('lost',5)]:
  base=s0[r+'/metrics/A-M'][:,:,i].sum((0,1))/20
  strict=s1[r+'/metrics/A-M'][:,:,i].sum((0,1))/20
  summary[r][key+'_change_B']=[strict[3,0]-base[3,0],strict[3,1]-base[3,2],strict[3,2]-base[3,1]]
 for t,blocks in [('25',s0),('20',s1)]:
  union=sum(blocks[r+'/support/'+a].sum(0) for a in ('M','A'))
  summary[r]['support_'+t]=np.count_nonzero(union,axis=0).tolist()
with (D/'opportunity_events.csv').open('w',encoding='utf8',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print(json.dumps(summary))
