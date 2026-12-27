"""Resample paired geographic and training blocks. Families correspond to the fixed comparisons in Appendix J."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,hashlib,csv,json
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions required')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rd(f):return json.loads(f.read_bytes())
pin='f18fa9b6e7530978b9d941872ff1e95b559c15084a009345d8f644f79b392bba'
assert sha(D/'stats.npz')==pin==rd(D/'solution.json')['blocks']
X=np.load(D/'stats.npz',allow_pickle=False)
cuts=['14.14','20','28.28','four']
def save(label,rows):
 with (D/(label+'.csv')).open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
rng=np.random.default_rng(234)
def w(n):return np.vstack([np.ones(n),rng.multinomial(n,[1/n]*n,10000)])
wm=(w(5)[:,:,None]*w(14)[:,None,:]).reshape(-1,70)
def rewt(v):
 return wm@v.reshape(70,-1)
effects=[];levels=[];outcomes=[];large=[];flow=[];info={};check=[]
def family(name,values,n):
 assert len(values)==n
 x=np.stack(list(values.values()),axis=1);valid=np.isfinite(x).all(1)
 assert valid[0]
 x=x[valid];sd=x[1:].std(0);good=sd>1e-10
 mult=np.percentile((abs((x[1:,good]-x[0,good])/sd[good])).max(axis=1),95)
 info[name]=dict(size=n,active=int(good.sum()),critical=float(mult),retained=int(valid.sum()-1))
 for key,pt,se,ok in zip(values,x[0],sd,good):
  typ,r,m,p,metric=key
  effects.append(dict(family=name,cut=typ,region=r,model=m,contrast=p,metric=metric,estimate=pt,lo=pt-mult*se if ok else '',hi=pt+mult*se if ok else '',sd=se))
def reverse(v):
 return v[:,[0,2,1]]
def region_diff(m,r,p,typ,score):
 low,mid,high=score[0,1],score[0,0],score[0,2]
 assert np.all(score[:,1]<=score[:,0]+1.e-8)and np.all(score[:,2]>=score[:,0]-1.e-8)
 outcomes.append(dict(cut=typ,region=r,model=m,contrast=p,default=mid,minimum=low,maximum=high,
  sign='positive' if low>1e-9 else 'negative'if high< -1e-9 else 'ambiguous'))
 if typ=='four':
  if m!='d3-momo':four[typ,r,m,p,'correct']=score[:,0]
  return
 ip=m=='d3-momo'
 (inter if ip else primary)[typ,r,m,p,'correct']=score[:,0]
 for t,ix in [('minimum',1),('maximum',2)]:
  (intbounds if ip else bounds)[typ,r,m,p,t]=score[:,ix]
primary={};inter={};four={};parts={};bounds={};intbounds={};changes={};contr={}
for tag in sorted(f for f in X if f.startswith('conf/')):
 _,r,m,a=tag.split('/');lists=40 if m=='CNN'else 20
 refs=X['ref/'+r]
 for k,typ in enumerate(cuts):
  f=X[tag][k];b=X[f'bound/{r}/{m}/{a}'][k]
  assert np.all(f.sum(-1)==refs[k][None]*lists//5)
  same=np.trace(f[:,:,:,:4],axis1=2,axis2=3)
  assert np.array_equal(same,b[:,:,0,0])
  n=refs[k].sum()
  confusion=f.sum((0,1))/lists
  c=b[:,:,0].sum((0,1))*100/(n*lists)
  levels.append(dict(cut=typ,region=r,model=m,arm=a,sites=int(n),lists=lists,hit_pct=100*confusion[:,:4].sum()/n,correct_pct=c[0],minimum_pct=c[1],maximum_pct=c[2]))
  for g in range(4 if k==3 else 2):
   obs=confusion[g]
   flow.append(dict(cut=typ,region=r,model=m,arm=a,ref_group=g,sites=int(refs[k,:,g].sum()),miss=obs[4],down=obs[:g].sum(),correct=obs[g],up=obs[g+1:4].sum(),**{'to_'+str(i):o for i,o in enumerate(obs[:4])}))
for tag in sorted(f for f in X if f.startswith('pair/')):
 _,r,m,p=tag.split('/');a,b=p.split('-');lists=40 if m=='CNN'else 20
 scores=X[f'bound/{r}/{m}/{a}']-X[f'bound/{r}/{m}/{b}'][...,[0,2,1]]
 refs=X['ref/'+r]
 for k,typ in enumerate(cuts):
  n=refs[k].sum(-1);den=rewt(np.tile(n,(5,1)))[:,0]*lists/5
  assert np.all(den>0)
  S=100*rewt(scores[k,:,:,0,:])/den[:,None]
  contr[typ,r,m,p]=S
  region_diff(m,r,p,typ,S)
  mat=X[tag][k].sum(axis=2);g=X[f'parts/{r}/{m}/{p}'][k]
  assert np.array_equal(mat[:,:,2]-mat[:,:,6],g[:,:,0,0,0])
  assert np.array_equal(mat[:,:,5]-mat[:,:,7],g[:,:,0,1,0])
  assert np.array_equal(scores[k,:,:,:,0],g[...,0].sum(-1))
  for size,col in [('all',0),('upper',1)]:
   hit=scores[k,:,:,col,:].sum((0,1))/lists
   sub=g[:,:,col].sum((0,1))/lists
   sites=n.sum()if col==0 else refs[k,:,-1 if k==3 else 1].sum()
   bmat=X[tag][k].sum((0,1,2))/lists if col==0 else X[tag][k,:,:,1].sum((0,1))/lists
   large.append(dict(cut=typ,region=r,model=m,contrast=p,group=size,sites=int(sites),delta=hit[0],minimum=hit[1],maximum=hit[2],recovery=sub[0,0],recovery_min=sub[0,1],recovery_max=sub[0,2],repair=sub[1,0],repair_min=sub[1,1],repair_max=sub[1,2],**{s+t:bmat[h]for h,(s,t)in enumerate((s,t)for s in 'UXC'for t in 'UXC')}))
  if k<3:
   for j,metric in enumerate(['recovery','repair']):
    parts[typ,r,m,p,metric]=100*rewt(g[:,:,0,j,0])[:,0]/den
 for typ in [cuts[0],cuts[2]]:
  changes[typ,r,m,p,'minus20']=contr[typ,r,m,p][:,0]-contr['20',r,m,p][:,0]
for typ in cuts:
 for r in ['west','east']:
  for p in ['A-M','A-H','H-M']:
   score=contr[typ,r,'d3',p]-reverse(contr[typ,r,'momo',p])
   region_diff('d3-momo',r,p,typ,score)
family('fixed',primary,120)
family('interaction',inter,18)
family('change',changes,80)
family('components',parts,240)
family('four',four,40)
family('endpoints',bounds,240)
family('interaction_bounds',intbounds,36)
assert len(effects)==774
assert len(outcomes)==184 and len(large)==320 and len(levels)==124
for label,data in [('effects',effects),('bounds',outcomes),('levels',levels),('by_size',flow),('transitions',large)]:save(label,data)
(D/'families.json').write_text(json.dumps(info,indent=2),encoding='utf8')
print(info)
