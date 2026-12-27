"""Exact maximum matching bounds for fixed lists from anonymized edge summaries."""
import json,sys,os,time,itertools
from collections import defaultdict
from pathlib import Path
for x in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[x]='1'
import numpy as np
from scipy.optimize import linear_sum_assignment
if not __debug__:raise RuntimeError('Assertions are required')
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_bytes())
arms=['M','A','V','H','P','A0']
pairs=['A-M','A-V','M-V','A-H','H-M','P-A','P-A0']
cuts=np.array([10*np.sqrt(2),20,20*np.sqrt(2)])
grid=np.linspace(10,80,27)
def groups(d,ok,tol):
 upper=ok&(d>=20)
 def eligible(t):return upper&np.any(abs(grid[grid<20,None]-d)<=d*t,axis=0)
 common=eligible(.20);broad=eligible(.25);can=eligible(tol)
 assert not (common&~broad).any()
 near=upper&(d*(1-tol)<20)
 assert not (can&~near).any()
 return dict(full=ok,upper=upper,can=can,blocked=upper&~can,common=common,lost=broad&~common,never=upper&~broad,near=near,far=upper&~near,upper14=ok&(d>=cuts[0]),upper28=ok&(d>=cuts[2]))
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
def states(obs,d):
 # U=0, X=1, C=2. Dimensions: cut and site.
 return ((obs[None,:]>=0).astype('i2')*(1+((obs[None,:]>=cuts[:,None])==(d[None,:]>=cuts[:,None]))))
def solve_one(entry,d,band,ok,gs,tol):
 n=len(d);nb=defaultdict(list);y=grid[np.array(entry['template'],int)]
 for a,j in entry['edges']:nb[j].append(a)
 owner=np.full(n,-1,dtype=int)
 for a,j in entry['chosen']:
  assert owner[j]<0 and a in nb[j]
  owner[j]=a
 assert len(set(owner[owner>=0]))==len(entry['chosen'])
 obs=np.where(owner>=0,y[owner],-1.);st=states(obs,d)
 possible=st[1]==1;edge=np.zeros(n,bool)
 factors=[]
 for ids in connected(nb):
  assert len(set(band[ids]))==1
  for j in ids:edge[j]=np.any(y[nb[j]]<20)
  if len(ids)==1 and len(nb[ids[0]])==1:
   assert owner[ids[0]]==nb[ids[0]][0];continue
  pred=sorted(set(a for j in ids for a in nb[j]))
  # A rectangular assignment with cardinality as primary objective.
  w=np.array([[int(a in nb[j])for a in pred]for j in ids])
  top=int(w[linear_sum_assignment(w,maximize=True)].sum())
  assert top==sum(owner[ids]>=0)
  solutions=[]
  for z in itertools.product(*[[-1]+nb[j]for j in ids]):
   used=[a for a in z if a>=0]
   if len(used)!=top or len(set(used))!=top:continue
   z=np.array(z);solutions.append(states(np.where(z<0,-1.,y[z]),d[ids]))
  mat=np.unique(solutions,axis=0)
  assert np.any(np.all(mat==st[:,ids],axis=(1,2)))
  possible[ids]=(mat[:,1,:]==1).any(axis=0)
  # Independent check via a cardinality-dominating weight for each cut.
  for i,c in enumerate(cuts):
   weight=w*ok[ids,None]*((d[ids,None]>=c)==(y[pred]>=c))
   scores=((mat[:,i,:]==2)*ok[ids]).sum(1)
   for sign in [1,-1]:
    cost=w*(top+1)+sign*weight
    ij=linear_sum_assignment(cost,maximize=True)
    assert w[ij].sum()==top and weight[ij].sum()==(scores.min()if sign<0 else scores.max())
  if len(mat)>1:factors.append((ids,mat))
 assert not (edge&gs['upper']&~gs['can']).any()
 assert not (possible&gs['upper']&~edge).any()
 support=np.stack([edge,possible,st[1]==1])&gs['upper']
 return st,factors,support
def score(a,b):
 R=((a==2)&(b==0)).astype('i4')-((a==0)&(b==2))
 C=((a==2)&(b==1)).astype('i4')-((a==1)&(b==2))
 return np.stack([R+C,R,C,R-C],axis=-1)
def project(mat,mask):
 # mat: configurations x cuts x sites x terms
 return np.einsum('agnt,gn->agt',mat[:,kix],mask)
def run(t):
 global kix
 start=time.time();ref=read('ref.json');block=read('graph'+t+'.json');tol=int(t)/100
 assert block['tolerance']==tol and block['lists']==240
 results={};counts=defaultdict(int)
 for r,geo in ref.items():
  d,band,ok=[np.array(geo[k])for k in ('diameter','band','complete')]
  gs=groups(d,ok,tol);names=list(gs);mask=np.stack(list(gs.values())).astype('i4')
  kix=np.array([0 if k=='upper14'else 2 if k=='upper28'else 1 for k in gs])
  # The two auxiliary cutpoints are only applied to their respective upper groups.
  results['names']=np.array(names)
  results[r+'/den']=den=np.stack([np.bincount(band[m],minlength=14)for m in gs.values()])
  results[r+'/ids']=mask
  for u in arms:
   results[r+'/level/'+u]=np.zeros((5,14,3,3),np.int32)
   results[r+'/support/'+u]=np.zeros((5,len(d),3),np.int32)
  for p in pairs:
   results[r+'/metrics/'+p]=np.zeros((5,14,len(gs),4,3),np.int32)
   results[r+'/cells/'+p]=np.zeros((5,14,len(gs),9),np.int32)
  for z,b,k in itertools.product(range(5),range(2),range(2)):
   solved={}
   for u in arms:
    e=block['items'][f'd3.{z}.{b}.{u}.{r}']['views'][k]
    s,ff,sp=solved[u]=solve_one(e,d,band,ok,gs,tol)
    counts['lists']+=1;counts['edges']+=len(e['edges']);counts['matches']+=len(e['chosen'])
    counts['slots']+=e['K']
    results[r+'/support/'+u][z]+=sp.T
    lvl=results[r+'/level/'+u][z]
    for col,ms in enumerate([np.ones(len(d),bool),ok,gs['upper']]):
     np.add.at(lvl[:,col,:],(band[ms],s[1,ms]),1)
   for p in pairs:
    left,right=p.split('-');a,fa,_=solved[left];b0,fb,_=solved[right]
    base=score(a,b0)
    met=results[r+'/metrics/'+p][z];cells=results[r+'/cells/'+p][z]
    regular=mask[...,None]*base[kix]
    val=np.zeros((14,len(gs),4),np.int32)
    np.add.at(val,band,regular.transpose(1,0,2))
    met[:]+=val[...,None]
    raw=3*b0[kix]+a[kix]
    for i,m in enumerate(mask):
     idx=band*9+raw[i];cells[:,i]+=np.bincount(idx[m>0],minlength=126).reshape(14,9)
    factors=fa+fb
    for comp in connected({i:f[0]for i,f in enumerate(factors)}):
     ids=sorted({x for i in comp for x in factors[i][0]})
     if not ok[ids].any():continue
     assert len(set(band[ids]))==1
     ss=[]
     for opts in itertools.product(*[factors[i][1]for i in comp]):
      x,y=a[:,ids].copy(),b0[:,ids].copy()
      for i,op in zip(comp,opts):
       dest=x if i<len(fa)else y
       dest[:,np.searchsorted(ids,factors[i][0])]=op
      ss.append(score(x,y))
     obs=regular[:,ids].sum(1);poss=project(np.array(ss),mask[:,ids])
     assert np.any(np.all(poss==obs,axis=(1,2)))
     met[band[ids[0]],:,:,1]+=poss.min(axis=0)-obs
     met[band[ids[0]],:,:,2]+=poss.max(axis=0)-obs
  for p in pairs:
   v=results[r+'/metrics/'+p];c=results[r+'/cells/'+p]
   assert (v[...,1]<=v[...,0]).all()and(v[...,0]<=v[...,2]).all()
   assert (c.sum(-1)==4*den.T).all()
   R=c[...,2]-c[...,6];C=c[...,5]-c[...,7]
   assert np.array_equal(v[...,0],np.stack([R+C,R,C,R-C],axis=-1))
   assert not v[:,:,names.index('blocked'),2,:].any()
   assert np.array_equal(v[:,:,1,:,0],v[:,:,4:7,:,0].sum(axis=2))
 assert counts['lists']==240 and counts['slots']==73440
 np.savez_compressed(D/('blocks'+t+'.npz'),**results)
 print(json.dumps(dict(tol=tol,elapsed=time.time()-start,**counts)))
if __name__=='__main__':run(sys.argv[1])
