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
def rows(f):return list(csv.DictReader((D/f).read_text(encoding='utf-8-sig').splitlines()))
def compare(vals,labels,file,seed):
 ref=rows(file);tab=np.stack([vals[tuple(x[k]for k in labels)]for x in ref],axis=0)
 sd=tab[:,1:].std(axis=1);est=tab[:,0]
 crit=np.percentile(np.max(abs((tab[:,1:]-est[:,None])/sd[:,None]),axis=0),95)
 vals=np.stack([est,est-crit*sd,est+crit*sd],axis=1)
 assert np.isfinite(vals).all()
 expected=np.array([[float(x[k])for k in ['est','lo','hi']]for x in ref])
 if seed<=251:assert np.max(abs(vals-expected))<1.e-7
 res=[]
 for x,(e,l,h),(_,l0,h0) in zip(ref,vals,expected):
  flip=int((l0>0)!=(l>0)or(h0<0)!=(h<0))
  res.append(dict(contrast='.'.join(x[k]for k in labels),seed=seed,est=e,lo=l,hi=h,changed=flip))
  if flip:print('sensitive',res[-1])
 print(file,seed,len(res),round(crit,6))
 return res
def w(seed,times):
 g=np.random.default_rng(seed)
 f=np.vstack([np.ones(5),g.multinomial(5,[.2]*5,times)])
 b=np.vstack([np.ones(14),g.multinomial(14,[1/14]*14,times)])
 return f,b
if (D/'bands.npz').exists():
 d=np.load(D/'bands.npz')
 for seed,times in [(250,10000),(250001,100000)]:
  f,b=w(seed,times);means={};tab={}
  for key in d.files:
   if '.' not in key:continue
   model,t,a=key.split('.');ar=d[key];y=0
   for k,side in enumerate(['west','east']):
    n=ar[k,:,:,:,:,:14].sum(axis=(1,2,3))
    numerator=((f@n)*b).sum(1)
    y=y+50*numerator/(5*2*2*3*(b@d[side]))
   means[model,t,a]=y
  for model in ['d3','momo']:
   for a,c in ['PA','PM','PV','AM','AV','MV']:
    name=a+'-'+c
    for t in ['12','96']:tab[model,name,t]=means[model,t,a]-means[model,t,c]
    tab[model,name,'96minus12']=tab[model,name,'96']-tab[model,name,'12']
  results=[]
  for file in ['routes_ci.csv','control_ci.csv']:results.extend(compare(tab,['model','gap','tiles'],file,seed))
  if seed==250001:write('precision',results)
else:
 d=np.load(D/'stats.npz')
 for seed,times in [(251,10000),(251001,100000)]:
  f,b=w(seed,times);tab={};m={}
  for k in d.files:
   r,a,tag=k.split('.')
   if a not in ('A','M','V')or tag not in ('grid','nearest','one','two','AM','AV','MV'):continue
   n,y=d[k].sum((1,2)).transpose(1,0,2)[:2]
   m[r,a,tag]=((f@y)*b).sum(1)/((f@n)*b).sum(1)
  for r in ['west','east']:
   for a in 'AMV':
    tab[r,a,'grid']=m[r,a,'grid']
    tab[r,a,'grid-nearest']=m[r,a,'grid']-m[r,a,'nearest']
    for z in ['one','two']:tab[r,a,z+'-grid']=m[r,a,z]-m[r,a,'grid']
   for pair in ['AM','AV','MV']:
    a,c=pair;tab[r,a+'-'+c,'shared']=m[r,a,pair]-m[r,c,pair]
  results=compare(tab,['region','arm','endpoint'],'bias_ci.csv',seed)
  if seed==251001:write('precision',results)
 common=read('paired.json');assert len(common)==42;write('matched_controls',common)
 z=rows('route_sensitivity.csv');n=0
 for region in ['west','east']:
  for mode in ['grid','native','wide']:
   for det in ['ring','vote']:
    v={x['arm']:float(x['pct'])for x in z if [x[k]for k in ['region','mode','det']]==[region,mode,det]}
    assert v['P']>v['A']>v['M']>v['V'];n+=1
 print(n,'point orderings verified')
