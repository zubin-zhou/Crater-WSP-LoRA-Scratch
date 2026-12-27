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
z=read('anchors.json')
assert sha('stats.npz')==z['stats']
data=np.load(D/'stats.npz',allow_pickle=False)
u=weights(251);m={};levels=[];series={};pairs=[]
for key in data.files:
 r,a,tag=key.split('.');b=data[key];assert b.shape==(5,2,2,4,14)
 for k,det in enumerate(['ring','vote','both']):
  block=b.sum(2)if k==2 else b[:,:,k]
  totals=block.sum((0,1,3));n,s,ab,cross=totals
  levels.append(dict(region=r,arm=a,condition=tag,det=det,hits=int(n),bias=s/n,mae=ab/n,beyond25=int(cross)))
  m[r,a,tag,det]=levels[-1]
  if k==2:
   den,num=[u@block[:,:,i].sum(1).reshape(70)for i in [0,1]]
   series[r,a,tag]=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
   assert abs(series[r,a,tag][0]-s/n)<1.e-9
for x in z['replicate']:
 v=m[x['region'],x['arm'],'grid','both']
 assert v['hits']==int(x['matches']) and max(abs(float(x[k])-v[k])for k in ['bias','mae'])<5.1e-7
for x in z['check248']:
 v=m[x['region'],x['arm'],x['condition'],x['det']]
 assert v['hits']==x['matches']
out={}
for r in ['west','east']:
 for a in 'MAV':
  y=series[r,a,'grid']
  out[r,a,'grid']=y;out[r,a,'grid-nearest']=y-series[r,a,'nearest']
  for tag in ['one','two']:
   out[r,a,tag+'-grid']=series[r,a,tag]-y
   for det in ['ring','vote','both']:
    assert m[r,a,tag,det]['hits']==m[r,a,'grid',det]['hits']
 for pair in ['AM','AV','MV']:
  a,b=pair;out[r,a+'-'+b,'shared']=series[r,a,pair]-series[r,b,pair]
  for det in ['ring','vote','both']:
   x,y=[m[r,j,pair,det]for j in pair]
   assert x['hits']==y['hits']
   total=m[r,a,'grid',det]['bias']-m[r,b,'grid',det]['bias']
   shared=x['bias']-y['bias']
   pairs.append(dict(region=r,pair=a+'-'+b,det=det,n=x['hits'],first=x['bias'],second=y['bias'],shared=shared,all_difference=total,composition_remainder=total-shared))
assert len(out)==30
family(out,'bias_ci',['region','arm','endpoint'])
write('bias_levels',levels);write('bias_pairs',pairs);write('geometry_controls',z['controls']);write('route_sensitivity',z['sens'])
print('prior checks',len(z['replicate']),len(z['check248']),'rows',len(levels),len(pairs),'controls',len(z['controls']))
