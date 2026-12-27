"""Run from the aggregate package with Python 3 and NumPy. No model or original imagery needed."""
from pathlib import Path
import json,hashlib,os,csv,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
D=Path(__file__).resolve().parent
assert __debug__
def read(n):return json.loads((D/n).read_bytes())
def write(n,t):
 with (D/(n+'.csv')).open('w',newline='',encoding='utf-8-sig')as f:
  o=csv.DictWriter(f,fieldnames=list(t[0]),lineterminator='\n');o.writeheader()
  for q in t:o.writerow({k:round(float(v),8)if isinstance(v,(float,np.floating)) else v for k,v in q.items()})
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
def weights(seed):
 g=np.random.default_rng(seed);u=g.multinomial(5,[1/5]*5,10000);v=g.multinomial(14,[1/14]*14,10000)
 return np.vstack([np.ones((1,70)),(u[:,:,None]*v[:,None,:]).reshape(-1,70)])
def family(t,fn,cols):
 a=np.stack(list(t.values()),1);ok=np.isfinite(a).all(1);assert ok[0] and ok.sum()>9900
 b=a[1:][ok[1:]];sd=b.std(0);assert (sd>0).all()
 crit=np.quantile(np.max(abs(b-a[0])/sd,1),.95)
 out=[dict(**dict(zip(cols,k)),est=x,lo=x-crit*u,hi=x+crit*u,sd=u,critical=crit,rejected=int((~ok).sum()))for k,x,u in zip(t,a[0],sd)]
 write(fn,out);print(fn,len(out),'critical',round(crit,5),'excluded',int((~ok).sum()))
from itertools import product
ref=read('anchors.json')
assert sha('bands.npz')==ref['hash'] and ref['lists']==1920 and ref['checks']==48
z=np.load(D/'bands.npz',allow_pickle=False);levels=[];points={};raw=[];u=weights(250)
for model,budget,arm in product(['d3','momo'],[12,96],'MAVP'):
 key=f'{model}.{budget}.{arm}';sides=[];s=[];parts=z[key]
 assert parts.shape==(2,5,2,2,3,15)
 for j,reg in enumerate(['west','east']):
  cap=np.array([178,357,714]if j==0 else [127,255,510]);den=z[reg];n=den.sum()
  b=parts[j];cnt=b[...,14];hit=b[...,:14];v=hit.sum(-1)
  assert np.all(cnt<=cap) and np.all(v<=cnt)and np.all(hit<=den)and (np.diff(v,axis=-1)>=0).all()and np.all(hit>=0)
  num=u@hit.mean((1,2,3)).reshape(70);d=u@np.tile(den,5)
  assert np.min(d)>0
  y=100*num/d;sides.append(y);s.append(v.astype(float)*100/n)
  assert abs(y[0]-s[-1].mean())<1.e-9
  if key in ref['old']:assert abs(y[0]-ref['old'][key][j])<1.e-8
 p=(sides[0]+sides[1])/2;points[model,budget,arm]=p
 a=np.stack(s)
 levels.append(dict(model=model,tiles=budget,arm=arm,recall=p[0],west=sides[0][0],east=sides[1][0],K=a[...,1].mean(),ring=a[:,:,:,0,:].mean(),vote=a[:,:,:,1,:].mean(),short=int((parts[...,14]<np.array([[178,357,714],[127,255,510]])[:,None,None,None,:]).sum()),lists=120))
 for axis,(name,labels)in enumerate([('strip',['west','east']),('draw',range(5)),('split',range(2)),('detector',['ring','vote']),('cap',['half','K','double'])]):
  for i,label in enumerate(labels):
   raw.append(dict(model=model,tiles=budget,arm=arm,by=name,value=label,recall=a.take(i,axis=axis).mean()))
write('recall',levels);write('subsets',raw)
for filename,group in [('control_ci',['PA','PV','PM']),('routes_ci',['AM','AV','MV'])]:
 t={}
 for model in ['d3','momo']:
  for a,b in group:
   g=a+'-'+b
   for j in [12,96]:t[model,g,str(j)]=points[model,j,a]-points[model,j,b]
   t[model,g,'96minus12']=t[model,g,'96']-t[model,g,'12']
 assert len(t)==18
 family(t,filename,['model','gap','tiles'])
print('Verified',len(ref['old']),'historical pairs of strip means and',ref['lists'],'lists')
