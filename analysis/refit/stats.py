"""Paired audit for discrete and native mask diameters. Run in extracted folder with assertions enabled."""
import numpy as np, json,hashlib,csv,itertools,sys,math,os
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as R
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/name).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rows(name):return list(csv.DictReader((D/name).read_text(encoding='utf-8-sig').splitlines()))
def write(name,data):
 with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader()
  for r in data:w.writerow({k:(round(float(v),9)if isinstance(v,(float,R))else v)for k,v in r.items()})
assert __debug__
for k,h in read('inputs.json').items():assert sha(D/k)==h,k
ref=read('ref.json');geom=read('geometry.json');orig=read('graph25.json')['items'];now=read('graphs.json')
assert read('remote.json')['hash']==sha(D/'graphs.json') and sha(D/'plan.md')==now['plan']
assert now['verified']==240 and now['slots']==73440 and set(orig)==set(now['items'])
regions=['west','east'];arms=['M','A','V','H','P','A0']
pairs=['A-M','A-V','M-V','A-H','H-M','P-A','P-A0']
cond=['grid','native','wide'];groups=['full','upper']
def sizes(v):return v['large']
def enumerate_sets(view):
 ed=defaultdict(list);sides=defaultdict(list)
 for i,j in view['edges']:ed[j].append(i);sides[i].append(j)
 assert len(set(map(tuple,view['edges'])))==len(view['edges'])
 selected=set(map(tuple,view['chosen']))
 assert all(i in ed[j]for i,j in selected)
 assert len({i for i,j in selected})==len({j for i,j in selected})==len(view['chosen'])
 unseen=set(ed);components=[]
 while unseen:
  waiting=[unseen.pop()];sites=set()
  while waiting:
   j=waiting.pop();sites.add(j)
   for i in ed[j]:
    for jj in sides[i]:
     if jj in unseen:unseen.remove(jj);waiting.append(jj)
  order=sorted(sites,key=lambda x:(len(ed[x]),x))
  @lru_cache(None)
  def go(k,used):
   if k==len(order):return [()]
   j=order[k];ans=list(go(k+1,used))
   for i in ed[j]:
    if used&(1<<i):continue
    ans.extend(((i,j),)+q for q in go(k+1,used|(1<<i)))
   best=max(map(len,ans))
   return [t for t in ans if len(t)==best]
  options=go(0,0)
  orig={e for e in selected if e[1]in sites}
  assert any(set(o)==orig for o in options)
  components.append((len(sites),len({i for j in sites for i in ed[j]}),sum(len(ed[j])for j in sites),options))
 return components
def connected(neighbors):
 # Vertices connected through at least one shared candidate (or variable factor).
 touching=defaultdict(set)
 for x,v in neighbors.items():
  for y in v:touching[y].add(x)
 todo=set(neighbors)
 while todo:
  q=[todo.pop()];comp=set(q)
  while q:
   x=q.pop()
   for y in neighbors[x]:
    fresh=touching[y]&todo
    q.extend(fresh);comp.update(fresh);todo.difference_update(fresh)
  yield sorted(comp)
def score(a,b):
 R=((a==2)&(b==0)).astype('i4')-((a==0)&(b==2))
 C=((a==2)&(b==1)).astype('i4')-((a==1)&(b==2))
 return np.stack([R+C,R,C,R-C],axis=-1)
def decode(key,k,index):
 v=dict(orig[key]['views'][k]);out=now['items'][key][k]
 assert out[0]['fixed']==out[1]['fixed']==out[2]['fixed']
 if index==0:
  v.update(large=[int(x>=4)for x in v['template']],**out[0])
 else:v=out[index]
 assert len(v['rank'])==len(v['large']) and sorted(set(v['rank']))==v['rank']
 assert max(v['rank'])<v['K'] and len(v['chosen'])<=v['K']
 return v
def solve(v,mask,truth,band):
 # All assignment solutions per nontrivial connected component. State 0 miss, 1 wrong, 2 correct.
 n=len(truth);large=v['large'];status=np.zeros(n,dtype=int)
 for i,j in v['chosen']:status[j]=1+int(large[i]==truth[j])
 ed=np.array(v['edges'],int)
 g=csr_matrix((np.ones(len(ed)),ed.T),shape=(len(large),n))
 assert (maximum_bipartite_matching(g,perm_type='column')>=0).sum()==len(v['chosen'])
 x=enumerate_sets(v)
 factors=[]
 for nr,nc,ne,opts in x:
  if len(opts)==1:continue
  sites=sorted({j for sol in opts for i,j in sol})
  assert len(set(band[sites]))==1
  choices=set()
  for sol in opts:
   st={j:1+int(large[i]==truth[j])for i,j in sol}
   choices.add(tuple(st.get(j,0)for j in sites))
  assert tuple(status[sites])in choices
  if len(choices)>1:factors.append((sites,sorted(choices)))
 # Direct assignment check for single-list max and min correct site totals
 check=[]
 for m in mask:
  value=np.zeros((len(large),n))
  i,j=ed.T
  hits=m[j]&(truth[j]==np.asarray(large)[i])
  value[i,j]=n+1
  counts=[]
  for sign in [-1,1]:
   value[i,j]=n+1+sign*hits
   a,b=linear_sum_assignment(value,maximize=True)
   ok=value[a,b]>0
   assert ok.sum()==len(v['chosen'])
   counts.append(round((value[a,b][ok].sum()-ok.sum()*(n+1))*sign))
  check.append(counts)
 return status,factors,np.array(check),x
def stat_pair(s1,s0,mask,band):
 a,fa,ca,_=s1;b,fb,cb,_=s0
 terms=score(a,b)
 regular=mask[...,None]*terms
 val=np.zeros((14,len(mask),4),int)
 np.add.at(val,band,regular.transpose(1,0,2))
 met=np.repeat(val[...,None],3,axis=3)
 factors=fa+fb
 for comp in connected({i:f[0] for i,f in enumerate(factors)}):
  ids=sorted({x for i in comp for x in factors[i][0]})
  assert len(set(band[ids]))==1
  if not mask[:,ids].any():continue
  opts=[]
  for prod in itertools.product(*(factors[i][1]for i in comp)):
   x=a[ids].copy();y=b[ids].copy()
   for i,q in zip(comp,prod):
    dest=x if i<len(fa)else y
    dest[np.searchsorted(ids,factors[i][0])]=q
   opts.append(mask[:,ids].astype(int)@score(x,y))
  obs=regular[:,ids].sum(axis=1)
  assert any(np.array_equal(u,obs)for u in opts)
  met[band[ids[0]],:,:,1]+=np.min(opts,axis=0)-obs
  met[band[ids[0]],:,:,2]+=np.max(opts,axis=0)-obs
 assert np.array_equal(met.sum(0)[:,0,1:],ca-cb[:,::-1])
 assert np.all(met[:,:,0,0]==met[:,:,1,0]+met[:,:,2,0])
 assert np.all(met[:,:,3,0]==met[:,:,1,0]-met[:,:,2,0])
 return met
def frac_records(v,comps,mask):
 def counts(s):
  a=[v['large'][i]for i,j in s if mask[j]]
  return len(a),sum(a)
 chosen=counts(v['chosen']);options={(0,0)}
 for nr,nc,ne,opts in comps:
  opts2=set(counts(sol)for sol in opts)
  options={(i+k,j+l)for i,j in options for k,l in opts2}
 assert chosen in options and min(a for a,b in options)>0
 return chosen, options
def shares(arr,ix):
 base=[arr[i][0]for i in ix]
 point=R(sum(q[1]for q in base),sum(q[0]for q in base))
 opts={(0,0)}
 for i in ix:opts={(a+x,b+y)for a,b in opts for x,y in arr[i][1]}
 rates={R(b,a)for a,b in opts};assert point in rates
 return point,rates
def rates(rr):
 r,s=shares(rr,range(0,20,2));v,t=shares(rr,range(1,20,2))
 return {'ring':(r,s),'vote':(v,t),'hits':shares(rr,range(20)),'equal_detectors':((r+v)/2,{(x+y)/2 for x in s for y in t})}
def fmtterms(dst,table):
 for j,k in enumerate(['G','R','C','B']):
  for h,q in enumerate(['base','min','max']):dst[k+'_'+q]=table[j,h]
 return dst
mats={};den={};raw=[];summ=[];quality=[];win=[];effects=[];composition=[];blocks={}
for reg in regions:
 d=np.array(ref[reg]['diameter']);truth=d>=20;band=np.array(ref[reg]['band']);ok=np.array(ref[reg]['complete'],bool)
 mask=np.stack([ok,ok&truth]);inner=(d<40)&(np.array(geom[reg]['max_diameter'])>=40)
 assert (d>=10).all()and np.all(~inner|ok)
 den[reg]=np.array([np.bincount(band[m],minlength=14)for m in mask])
 cat={'full':ok,'common40':inner}
 for ci,c in enumerate(cond):
  scores=defaultdict(list);qual=defaultdict(list);tracked=defaultdict(list)
  for z,b,k in itertools.product(range(5),range(2),range(2)):
   sol={}
   for arm in arms:
    key=f'd3.{z}.{b}.{arm}.{reg}'
    v=decode(key,k,ci);st,ff,mm,comps=sol[arm]=solve(v,mask,truth,band)
    scores[arm].append(st)
    if arm in ('A','V'):
     for tag,m in cat.items():tracked[arm,tag].append(frac_records(v,comps,m))
    if ci:
     s=dict(v['summary'])
     v0=decode(key,k,0);ids=[j for i,j in v0['chosen']]
     assert ids==sorted(ids)
     newrep=np.array(v['original_rescored'],int)
     first=np.array([v0['large'][i]for i,j in v0['chosen']])
     assert len(ids)==len(newrep) and np.all((newrep==0)|(newrep==1))
     for label,gate in zip(groups,mask):
      g=gate[ids]
      s[label+'_old']=int(((first==truth[ids])&g).sum())
      s[label+'_fixed']=int(((newrep==truth[ids])&g).sum())
      s[label+'_updated']=int(((st==2)&gate).sum())
     qual[arm].append(s)
   for pair in pairs:
    l,r=pair.split('-');key=reg,c,pair
    if key not in mats:mats[key]=np.zeros((5,2,2,14,2,4,3),int)
    mats[key][z,b,k]=stat_pair(sol[l],sol[r],mask,band)
  for arm in arms:
   for det,idx in [('both',range(20)),('ring',range(0,20,2)),('vote',range(1,20,2))]:
    if ci:
     s={n:sum(qual[arm][i][n]for i in idx)for n in qual[arm][0]}
     quality.append(dict(region=reg,arm=arm,mode=c,det=det,**s,mae0=s['base_ae']/s['overlap'],mae1=s['refined_ae']/s['overlap']))
    for g,m in enumerate(mask):
     sub=np.array([scores[arm][i][m]for i in idx]);n=m.sum();h=(sub>0).sum()/len(idx);u=(sub==2).sum()/len(idx)
     summ.append(dict(region=reg,mode=c,arm=arm,group=groups[g],det=det,n=n,hit=h,correct=u,wrong=h-u,miss=n-h,pct=100*u/n))
  for pair in pairs:
   key=reg,c,pair
   for g,name in enumerate(groups):
    v=mats[key][:,:,:,:,g,:,:]
    blocks['/'.join((*key,name))]=v.sum((1,2))
    for det,ix in [('both',[0,1]),('ring',[0]),('vote',[1])]:
     q=v[:,:,ix].sum(3).reshape(-1,4,3)
     out=fmtterms(dict(region=reg,mode=c,pair=pair,group=name,det=det,n=mask[g].sum(),wins=int((q[:,0,0]>0).sum()),never_loses=int((q[:,0,1]>=0).sum())),q.mean(0))
     effects.append(out)
  for tag,m in cat.items():
   p=R(int(truth[m].sum()),int(m.sum()))
   left=rates(tracked['A',tag]);right=rates(tracked['V',tag])
   for rule,(u,x)in left.items():
    v,y=right[rule]
    a=[abs(e-p)for e in x];b=[abs(e-p)for e in y]
    composition.append(dict(region=reg,mode=c,sites=tag,rule=rule,catalog=100*p,A=100*u,V=100*v,gap=100*(abs(u-p)-abs(v-p)),low=100*(min(a)-max(b)),high=100*(max(a)-min(b))))
  print(reg,c,flush=True)
# Compare original assignments and extrema to archived results
old=rows('contrasts.csv')
for row in effects:
 if row['mode']!='grid'or row['det']!='both':continue
 z=next(k for k in old if k['tol']=='25' and all(k[h]==row[h]for h in ['region','pair','group']))
 for key in z:
  if key[:2]in ['R_','C_','G_','B_']and key in row:assert abs(float(z[key])-row[key])<1e-7
for row in composition:
 if row['mode']!='grid':continue
 tag={'hits':'pooled','ring':'ring','vote':'vote','equal_detectors':'error_of_average'}[row['rule']]
 z=next(k for k in rows('equal_detector.csv')if k['strip']==row['region'] and k['rule']==tag and k['sites']==('all' if row['sites']=='full' else 'common40'))
 for ka,kb in [('gap','gap_pp'),('low','min_gap_pp'),('high','max_gap_pp')]:
  assert abs(row[ka]-float(z[kb]))<1.e-7
write('levels',summ);write('quality',quality);write('effects',effects);write('shares',composition)
np.savez_compressed(D/'point_blocks.npz',**blocks)
rng=np.random.default_rng(248)
a=rng.multinomial(5,[.2]*5,size=10000)
b=rng.multinomial(14,[1/14]*14,size=10000)
w=(a[:,:,None]*b[:,None,:]).reshape(-1,70)
valid=np.logical_and.reduce([(b@den[r].T>0).all(1)for r in regions])
raw=[];effects0=[];selections=[]
for r in regions:
 for gi,g in enumerate(groups):
  for pi,pair in enumerate(pairs[:3]):
   for q in ([0,3]if pi==0 and gi==1 else [0]):
    vals=[blocks['/'.join((r,t,pair,g))][...,q,0]for t in cond]
    for j,u in enumerate(vals+[vals[1]-vals[0],vals[2]-vals[0]]):
     num=w[valid]@u.reshape(-1)/20
     est=u.sum()/20
     if q==0:
      num=100*num/(b[valid]@den[r][gi]);est=100*est/den[r][gi].sum()
     raw.append(num);effects0.append(est)
     selections.append(dict(region=r,group=g,pair=pair,metric='correct_pp' if q==0 else 'R_minus_C',mode=(cond+['native-grid','wide-grid'])[j]))
     for i in (0,1,200,1002,9898):
      if not valid[i]:continue
      ia=np.repeat(np.arange(5),a[i]);ib=np.repeat(np.arange(14),b[i])
      v0=u[ia][:,ib].sum()/20
      if not q:v0=100*v0/den[r][gi][ib].sum()
      assert abs(v0-num[valid[:i].sum()])<1.e-8
mat=np.array(raw).T;assert mat.shape==(valid.sum(),70)
base=np.array(effects0)
sd=mat.std(0);nz=sd>1.e-10
crit=np.quantile(np.max(np.abs(mat[:,nz]-base[nz])/sd[nz],axis=1),.95)
for i,z in enumerate(selections):
 z.update(estimate=base[i],lo=base[i]-crit*sd[i],hi=base[i]+crit*sd[i],sd=sd[i])
write('intervals70',selections)
print('bootstrap',len(selections),valid.sum(),crit,nz.sum(),np.__version__)
(D/'stats.json').write_text(json.dumps(dict(seed=248,requested=10000,valid=int(valid.sum()),critical=crit,active=int(nz.sum()),prev=28*12,views=720,slots=73440)),encoding='utf8')
