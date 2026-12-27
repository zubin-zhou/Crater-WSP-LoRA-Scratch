"""Study 233. Paired crater state transitions, error on common hits, and source controls."""
from pathlib import Path
import os,hashlib,json,csv
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
D=Path(__file__).resolve().parent
assert __debug__ and hashlib.sha256((D/'blocks.npz').read_bytes()).hexdigest()=='29b134872b28273238774bf20af26d9f4887e29d8d29c8e2dd507e1b37781558'
def save(n,rows):
 with (D/(n+'.csv')).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
X=np.load(D/'blocks.npz',allow_pickle=False)
rng=np.random.default_rng(233)
def weights(n):
 return np.vstack([np.ones(n),rng.multinomial(n,[1/n]*n,10000)])
dw,bw=weights(5),weights(14)
W=(dw[:,:,None]*bw[:,None,:]).reshape(-1,70)
def weighted(x):return W@x.reshape(70,-1)
def rat(n,d):return np.divide(n,d,out=np.full_like(n,np.nan),where=d>0)
def boot(x):
 a=np.stack(list(x.values()),axis=1)
 keep=np.isfinite(a).all(1)
 assert keep[0]
 a=a[keep];dev=a[1:].std(0);active=dev>1e-10
 m=np.max(np.abs((a[1:,active]-a[0,active])/dev[active]),1)
 q=float(np.quantile(m,.95))
 return a[0],dev,active,q,int(keep.sum()-1)
def add(family,r,m,p,metric,vec):
 key=(r,m,p,metric)
 assert key not in families[family]
 families[family][key]=vec
families={name:{} for name in ['transitions','interaction','common','sizes']}
arms=[];tables=[];mutual=[];effects=[];meta={}
keymap={'U':0,'X':1,'C':2}
for name in sorted(X):
 if not name.startswith('arm/'):continue
 _,r,m,a=name.split('/')
 z=X[name];lists=40 if m=='CNN' else 20
 assert np.array_equal(z[:,:,:,0],np.broadcast_to(X['reference/'+r]*lists/5,z[:,:,:,0].shape))
 for size,ix in [('all',[0,1]),('small',[0]),('large',[1])]:
  n,hit,same,cross,bias,mae=z[:,:,ix,:].sum((0,1,2))
  assert hit==same+cross
  arms.append(dict(region=r,model=m,arm=a,size=size,sites=int(n/lists),lists=lists,matches=hit/lists,correct=same/lists,wrong=cross/lists,missed=(n-hit)/lists,hit_pct=100*hit/n,correct_pct=100*same/n,signed=bias/hit,mae=mae/hit))
for name in sorted(X):
 if not name.startswith('pair/'):continue
 _,r,m,p=name.split('/');a,b=p.split('-')
 data=X[name];lists=40 if m=='CNN'else 20
 for size,ix in [('all',[0,1]),('small',[0]),('large',[1])]:
  x=data[:,:,ix,:].sum(2)
  c=x.sum((0,1));arr=c[:9].reshape(3,3)
  n=arr.sum();hits=arr[1:,1:].sum()
  old=arr[1:,:].sum();new=arr[:,1:].sum()
  assert old+new-hits==n-arr[0,0]
  row=dict(region=r,model=m,contrast=p,size=size,sites=int(n/lists),lists=lists)
  tables.append(dict(row,**{s+t:arr[i,j]/lists for s,i in keymap.items() for t,j in keymap.items()}))
  mutual.append(dict(row,common_per_list=hits/lists,common_pct=100*hits/n,common_of_union_pct=100*hits/(n-arr[0,0]),both_list_instances=int(hits),left_signed=c[9]/hits,right_signed=c[10]/hits,left_mae=c[11]/hits,right_mae=c[12]/hits,delta_signed=(c[9]-c[10])/hits,delta_mae=(c[11]-c[12])/hits,net_recovered=(arr[0,2]-arr[2,0])/lists,net_corrected=(arr[1,2]-arr[2,1])/lists,correct_difference=(arr[:,2].sum()-arr[2,:].sum())/lists))
  u=weighted(x);n=u[:,:9].sum(axis=1)
  if size=='all':
   newhit=100*rat(u[:,2]-u[:,6],n)
   repair=100*rat(u[:,5]-u[:,7],n)
   both=u[:,4]+u[:,5]+u[:,7]+u[:,8]
   direct=100*rat(weighted(X[f'arm/{r}/{m}/{a}'][:,:,:,2].sum(2)-X[f'arm/{r}/{m}/{b}'][:,:,:,2].sum(2))[:,0],n)
   assert np.allclose(newhit+repair,direct,atol=1e-10,rtol=0,equal_nan=True)
   for key,v in [('correct',direct),('recovery',newhit),('repair',repair)]:add('transitions',r,m,p,key,v)
   for key,v in [('delta_mae',rat(u[:,11]-u[:,12],both)),('delta_signed',rat(u[:,9]-u[:,10],both))]:add('common',r,m,p,key,v)
  elif p in ('A-M','A-H','H-M','P-A','P-A0') and m!='CNN':
   mat=u[:,:9].reshape(-1,3,3);delta=mat.sum(1)-mat.sum(2)
   assert np.all(delta.sum(1)==0)
   for i,t in (enumerate(['miss_large','down','correct_large'])if size=='large' else [(1,'up')]):
    add('sizes',r,m,p,t,100*rat(delta[:,i],n))
for r in ('west','east'):
 for k in ['correct','recovery','repair']:
  for p in ['A-M','A-H','H-M']:
   z=families['transitions']
   add('interaction',r,'d3-momo',p,k,z[r,'d3',p,k]-z[r,'momo',p,k])
 for m in ('d3','momo','d3-momo'):
  z=families['interaction' if m=='d3-momo'else 'transitions']
  val=lambda p:z[r,m,p,'correct']
  assert np.allclose(val('A-M'),val('A-H')+val('H-M'),rtol=0,atol=1e-10)
for f,e in zip(families,[120,18,80,80]):
 d=families[f];assert len(d)==e
 v,sd,act,q,keep=boot(d)
 meta[f]=dict(contrasts=e,nonconstant=int(act.sum()),critical=q,retained=keep)
 for (r,m,p,key),point,se,ok in zip(d,v,sd,act):
  effects.append(dict(family=f,region=r,model=m,contrast=p,metric=key,estimate=point,lo=point-q*se if ok else '',hi=point+q*se if ok else '',sd=se,retained=keep))
assert len(tables)==len(mutual)==120 and len(arms)==93 and len(effects)==298
for n,rows in [('levels',arms),('states',tables),('common',mutual),('effects',effects)]:save(n,rows)
(D/'families.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print(meta)
