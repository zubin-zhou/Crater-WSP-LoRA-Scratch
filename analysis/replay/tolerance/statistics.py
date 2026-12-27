"""Statistical summaries. Inputs are the 25% and 20% block arrays in this folder."""
from pathlib import Path
import csv,json,os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
if not __debug__:raise RuntimeError('Assertions required.')
D=Path(__file__).resolve().parent
def save(n,rows):
 with (D/(n+'.csv')).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(n):return json.loads((D/n).read_bytes())
regions=['west','east'];arms=['M','A','V','H','P','A0']
pairs=['A-M','A-V','M-V','A-H','H-M','P-A','P-A0']
B={t:np.load(D/('blocks'+t+'.npz'),allow_pickle=False)for t in ('25','20')}
geo=read('ref.json')
def terms(v):
 return {a+'_'+b:float(v[i,j])for i,a in enumerate(('G','R','C','B'))for j,b in enumerate(('base','min','max'))}
hist=[];drop=[];levels=[];support=[];bands=[];joint=[];cells=[]
for t,x in B.items():
 for r in regions:
  geo_r=geo[r]
  mask=x[r+'/ids'].astype(bool);den=x[r+'/den']
  for h in range(14):
   bands.append(dict(region=r,tol=t,band=h,**{g:den[i,h] for i,g in enumerate(x['names'])}))
  for u in arms:
   raw=x[r+'/level/'+u].sum((0,1))
   for i,g in enumerate(['all','full','upper']):
    m=raw[i];sites=int(m.sum()//20);assert m.sum()==sites*20
    levels.append(dict(region=r,tol=t,route=u,group=g,sites=sites,hit=(m[1]+m[2])/20,correct=m[2]/20,cross=m[1]/20,miss=m[0]/20,correct_pct=m[2]*5/sites))
   q=x[r+'/support/'+u].sum(0)
   support.append(dict(region=r,tol=t,route=u,eligible=int(den[2].sum()),**{name:int((q[:,i]>0).sum()) for i,name in enumerate(['edge_sites','max_sites','chosen_sites'])},**{name:q[:,i].sum()/20 for i,name in enumerate(['edge_per_list','max_per_list','chosen_per_list'])}))
  for p in pairs:
   mat=x[r+'/metrics/'+p];c=x[r+'/cells/'+p]
   for i,g in enumerate(x['names']):
    n=int(den[i].sum())
    if not n:continue
    row=dict(region=r,tol=t,pair=p,group=g)
    v=mat[:,:,i];s=v.sum((0,1))/20;cc=c[:,:,i].sum((0,1))/20
    assert abs(cc.sum()-n)<1.e-8 and abs(cc[2]-cc[6]-s[1,0])<1.e-8 and abs(cc[5]-cc[7]-s[2,0])<1.e-8
    hist.append(dict(**row,n=n,bands=np.count_nonzero(den[i]),largest=den[i].max(),**terms(s),G_pp=100*s[0,0]/n,conservative_B=s[1,1]-s[2,2]))
    cells.append(dict(**row,**dict(zip(['UU','UX','UC','XU','XX','XC','CU','CX','CC'],cc))))
    if p!='A-M' or i>6:continue
    for axis,(dim,length,lists) in enumerate([('draw',5,16),('band',14,20)]):
     for h in range(length):
      subset=v.sum((0,1))-v.sum(1-axis)[h]
      if dim=='band'and int(den[i,h])==n:continue
      check=np.delete(v,h,axis=axis).sum((0,1))
      assert np.array_equal(subset,check)
      drop.append(dict(**row,drop=dim,index=h,remaining=n-(den[i,h]if dim=='band'else 0),lists=lists,**terms(subset/lists)))
# 96 jointly adjusted diagnostics, per retained list. Weights preserve pairing across both regions.
rng=np.random.default_rng(237)
a=rng.multinomial(5,[1/5]*5,size=10000)
b=rng.multinomial(14,[1/14]*14,size=10000)
w=(a[:,:,None]*b[:,None,:]).reshape(-1,70)
order=[];base=[]
for r in regions:
 for g in [0,1,4]:
  for pair in pairs[:3]:
   for i in [0,3]:
    if i==0 and g==4 or i==3 and (pair!='A-M' or g==0):continue
    for j in [0,1]:
     z={t:x[r+'/metrics/'+pair][:,:,g,i,j].astype(float) for t,x in B.items()}
     z['change']=z['20']-z['25']
     for t,delta in z.items():
      base.append(delta)
      order.append(dict(region=r,group=B['25']['names'][g],pair=pair,quantity=('G' if not i else 'B')+('_min' if j else '_base'),tol=t))
raw=np.array(base);assert raw.shape==(96,5,14)
theta=raw.sum((1,2))/20
rep=w@raw.reshape(96,70).T/20
assert np.isfinite(rep).all()
# Direct two-way resampling verification with explicit indices on selected replicates.
for n in (0,1,53,997,9999):
 ia=np.repeat(np.arange(5),a[n]);ib=np.repeat(np.arange(14),b[n])
 assert np.array_equal(rep[n],raw[:,ia,:][:,:,ib].sum((1,2))/20)
sd=rep.std(0)
assert (sd>0).all()
critical=float(np.quantile(np.max(np.abs(rep-theta)/sd,axis=1),.95))
for z,row in enumerate(order):
 joint.append(dict(**row,estimate=theta[z],sd=sd[z],low=theta[z]-sd[z]*critical,high=theta[z]+sd[z]*critical))
save('contrasts',hist);save('deletions',drop);save('levels',levels);save('opportunity',support);save('bands',bands);save('intervals96',joint);save('transitions',cells)
print(json.dumps(dict(contrasts=len(hist),deletions=len(drop),levels=len(levels),opportunity=len(support),joint=len(joint),critical=critical,replicates=len(a),numpy=np.__version__)))
