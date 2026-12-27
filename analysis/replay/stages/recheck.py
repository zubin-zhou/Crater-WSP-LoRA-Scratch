"""Post-review checks, conditional on the released block counts and attainable bounds."""
import os
for t in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[t]='1'
import numpy as np,json,csv,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Keep assertions enabled.")
def rd(f):return json.loads((D/f).read_bytes())
def save(n,rows):
 with (D/(n+'.csv')).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
X=np.load(D/'blocks.npz',allow_pickle=False)
rng=np.random.default_rng(236)
def weights(n):return np.vstack((np.ones(n,dtype=int),rng.multinomial(n,[1/n]*n,size=10000)))
a,b=weights(5),weights(14)
factors=(a[:,:,None]*b[:,None,:]).reshape(10001,70)
def sample(x):return factors@x.reshape((70,-1))
series={};levels=[];z={}
for model in ['d3','momo','CNN']:
 data={}
 for ar in 'MAV':
  r=X[model+'/'+ar]
  assert list(r[0].sum(0)[[0,2]])==[291*(8 if model=='CNN'else 4),169*(8 if model=='CNN'else 4)]
  w=sample(r)
  assert np.all(w[:,[0,2]]>0)
  v=100*w[:,[1,3,4]]/w[:,[0,2,2]]
  data[ar]=v
  z[model,ar]=r
  levels.append(dict(system=model,route=ar,all_hit=v[0,0],complete_hit=v[0,1],complete_correct=v[0,2]))
 for pair in ['M-V','A-M','A-V']:
  l,h=pair.split('-');base=data[l]-data[h]
  assert np.array_equal(z[model,l][:,:,[0,2]],z[model,h][:,:,[0,2]])
  for k,u in zip(['all_hit','complete_hit','complete_correct','coverage_change','bin_change'],np.column_stack([base,np.diff(base,axis=1)]).T):series[model,pair,k]=u
s=np.array(list(series.values())).T
assert s.shape==(10001,45)
sd=s[1:].std(0);assert np.all(sd>0)
q=np.quantile((np.abs(s[1:]-s[0])/sd).max(1),.95)
tests=[]
for key,obs,h in zip(series,s[0],sd):
 m,p,t=key
 tests.append(dict(system=m,contrast=p,metric=t,pp=obs,low=obs-q*h,high=obs+q*h))
# Cross-check an equivalent direct ratio for contrasts using paired differences before aggregation
diff=[]
for m,p,t in series:
 l,r=p.split('-')
 y,z0=z[m,l],z[m,r]
 def reduced(x):return np.r_[x.sum(),np.einsum('ni,ij,nj->n',a[1:],x,b[1:])]
 def val(j,k):return 100*reduced(y[:,:,j]-z0[:,:,j])/reduced(z0[:,:,k])
 raw=[val(1,0),val(3,2),val(4,2)]
 seq=raw+[raw[1]-raw[0],raw[2]-raw[1]]
 diff.append(np.max(abs(series[m,p,t]-seq[['all_hit','complete_hit','complete_correct','coverage_change','bin_change'].index(t)])))
assert max(diff)<1e-10
det=rd('direct.json')['result'];joint=rd('joint.json')['result']['blocks']
summ=[];drop=[];candidates=[];byband=[]
for r in ('west','east'):
 ref=X[r+'/den']
 assert np.array_equal(ref,det[r]['complete'])
 for i in range(14):
  info=dict(strip=r,band=i,north_lat=det[r]['lat_tops'][i],all_sites=det[r]['centers'][i],complete=int(ref[i]))
  info.update({n:d['by_band'][i]for n,d in det[r]['layers'].items()})
  byband.append(info)
 for ar,data in det[r]['ledger'].items():
  assert abs(sum(data[1:])-data[0])<1e-9
  candidates.append(dict(strip=r,arm=ar,slots=357 if r=='west'else 255,large_proposals=data[0],complete_large=data[1],complete_small=data[2],partial=data[3],unmatched=data[4]))
 for label,blk in joint[r].items():
  v=np.array(blk);chk=det[r]['layers'][label]
  raw=v.sum((0,1))
  assert raw[:3].tolist()==[chk['total'],*chk['bound']]
  if label=='all':
   assert np.array_equal(v[:,:,1:3],X[r+'/parts'])
   assert np.array_equal(X[r+'/pair'].sum((0,1)),chk['cells'])
  assert np.array_equal(v[:,:,3,0],v[:,:,1,0]-v[:,:,2,0])
  m=raw/20
  summ.append(dict(strip=r,group=label,n=chk['n'],active_bands=np.count_nonzero(chk['by_band']),max_in_band=max(chk['by_band']),**{a1+'_'+b1:m[i,j] for i,a1 in enumerate(['gain','recovery','correction','RminusC'])for j,b1 in enumerate(['base','min','max'])}))
  for typ,count in [('draw',5),('band',14)]:
   for k in range(count):
    vx=np.delete(v,k,axis=int(typ=='band'))
    lft=vx.sum((0,1))/(vx.shape[0]*4)
    minblock=np.delete(X[r+'/min'],k,axis=int(typ=='band'))
    denom=(np.delete(ref,k)if typ=='band'else ref).sum()
    drop.append(dict(strip=r,group=label,deleted=typ,index=k,default=lft[0,0],default_RminusC=lft[3,0],min_gain=lft[0,1],Rmin_minus_Cmax=lft[1,1]-lft[2,2],min_RminusC=lft[3,1],all_sizes_min_pp=100*minblock.sum()/(denom*minblock.shape[0]*4)))
save('stages',levels);save('tests45',tests);save('strata',summ);save('deletions',drop);save('ledger',candidates);save('bands',byband)
print(json.dumps(dict(replicates=10000,critical=q,paired_checks=len(diff),error=float(max(diff)),summaries=len(summ),deletions=len(drop),numpy=np.__version__)))
