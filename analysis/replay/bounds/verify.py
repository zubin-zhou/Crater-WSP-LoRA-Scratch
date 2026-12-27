"""Independent numerical checks on released aggregate arrays, without opening the graph-level records."""
import os,csv,hashlib,json,collections
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Assertions required.")
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def read(f):return json.loads((D/(f+'.json')).read_bytes())
def rows(f):
 with (D/(f+'.csv')).open(encoding='utf8')as g:return list(csv.DictReader(g))
summary=read('solution')
assert summary['protocol']=='adcc96b323f2210edee26ea5f0b728a32c72b97f6444a8e77fb0dd767a6d7bda' and summary['blocks']==sha('stats.npz') and summary['listchecks']==sha('listchecks.json')
log=read('listchecks')
assert len(log)==760==len(set((q['name'],q['det']) for q in log))
assert sum(q['hits']for q in log)==50678 and sum(q['edges']for q in log)==52554
assert sum(q['ways']>1 for q in log)==summary['multiple']==495
assert sum(q['switch_hit'] for q in log)==summary['switch_hit']==122
assert [sum(q['span'][k]>0 for q in log) for k in range(4)]==summary['counts']
X=np.load(D/'stats.npz',allow_pickle=False)
cuts=['14.14','20','28.28','four']
series=collections.defaultdict(dict)
rng=np.random.default_rng(234)
aa=rng.multinomial(5,[.2]*5,size=10000)
bb=rng.multinomial(14,[1/14]*14,size=10000)
def sample(t):
 return np.r_[t.sum(),np.sum((aa@t)*bb,axis=1)]
def check(fields,t):
 assert np.max(abs(np.asarray(fields,float)-np.asarray(t,float)))<1e-9,(fields,t)
def cell(q,ids):return tuple(q[i]for i in ids.split())
def index(f,attr):
 v={cell(q,attr):q for q in rows(f)};assert len(v)==len(rows(f));return v
lev=index('levels','cut region model arm')
by=index('by_size','cut region model arm ref_group')
tr=index('transitions','cut region model contrast group')
bounds=index('bounds','cut region model contrast')
def chk(q,keys,vals):check(cell(q,keys),vals)
def nl(m):return 40 if m=='CNN'else 20
states={};identities=0
for tag in X:
 if not tag.startswith('conf/'):continue
 _,r,m,a=tag.split('/')
 f_all=X[tag]
 hits=f_all[0,:,:,:,:4].sum((-2,-1))
 cnt=np.trace(f_all,axis1=3,axis2=4)
 assert np.array_equal(cnt[3],cnt[:3].sum(0)-2*hits)
 assert not np.any(f_all[3,:,:,:,:4][...,np.abs(np.arange(4)[:,None]-np.arange(4)[None,:])>1])
 identities+=hits.size
 nt=nl(m);b=X['bound/'+tag[5:]]
 records=[k for k in log if k['name'].split('.')[0]in (['R','U']if m=='CNN'else[m])and k['name'].endswith('.'+a+'.'+r)]
 assert len(records)==nt
 for k,c in enumerate(cuts):
  f=X[tag][k];g=3 if k==3 else 1
  if k<3:
   # independently coarsen each axis of four-bin confusion table
   G=np.zeros_like(f)
   for i in range(4):
    for j in range(5):
     G[:,:,int(i>k),4 if j==4 else int(j>k)]+=X[tag][3,:,:,i,j]
   assert np.array_equal(f,G)
  totals=f.sum(-1)
  assert np.array_equal(totals,np.broadcast_to(X['ref/'+r][k]*nt//5,totals.shape))
  z=totals.sum()//nt
  J=np.diagonal(f,axis1=2,axis2=3)
  hit=f[...,:4].sum(-1)
  split=lambda y:np.stack([y.sum(-1)-y[...,g],y[...,g]],-1)
  states[c,r,m,a]=np.stack([split(f[...,4]),split(hit-J),split(J)],-1)
  assert np.array_equal(b[k,...,0],np.stack([J.sum(-1),J[...,g]],-1))
  assert np.all(b[k,...,1]<=b[k,...,0])and np.all(b[k,...,2]>=b[k,...,0])
  assert b[k,:,:,0,2].sum()-b[k,:,:,0,1].sum()==sum(t['span'][k]for t in records)
  chk(lev.pop((c,r,m,a)),'sites lists hit_pct correct_pct minimum_pct maximum_pct',[z,nt,hit.sum()*100/(nt*z),*list(b[k,:,:,0].sum((0,1))*100/(nt*z))])
  for i in range(g+1):
   q=f[:,:,i].sum((0,1))/nt
   chk(by.pop((c,r,m,a,str(i))),'sites miss down correct up to_0 to_1 to_2 to_3',[q.sum(),q[-1],sum(q[:i]),q[i],sum(q[i+1:4]),*q[:4]])
assert not lev and not by
prior=read('prior')['values']
for tag in X:
 if not tag.startswith('pair/'):continue
 _,r,m,p=tag.split('/');l,h=p.split('-');u=nl(m)
 x,y=(X['bound/'+r+'/'+m+'/'+a] for a in [l,h])
 a0=prior[tag[5:]]
 low,high=summary['common_mae'][tag[5:]]
 assert low-1e-9<=a0['delta_mae']<=high+1e-9
 for k,c in enumerate(cuts):
  mat=X[tag][k].reshape(5,14,2,3,3)
  assert np.array_equal(mat.sum(-1),states[c,r,m,h])and np.array_equal(mat.sum(-2),states[c,r,m,l])
  d=mat.sum(2)
  den=sample(d.sum((2,3)))
  def pct(v):return sample(v)*100/den
  key=c,r,m,p
  raw=X['parts/'+tag[5:]][k]
  assert np.all(raw[...,1]<=raw[...,0])and np.all(raw[...,2]>=raw[...,0])
  for n,grp in enumerate(['all','upper']):
   g=d if n==0 else mat[:,:,1]
   counts=g.sum((0,1))/u
   t1=g[...,0,2]-g[...,2,0];t2=g[...,1,2]-g[...,2,1]
   assert np.array_equal(t1,raw[:,:,n,0,0])and np.array_equal(t2,raw[:,:,n,1,0])
   left=x[k,:,:,n];right=y[k,:,:,n]
   dif=np.stack((t1+t2,left[...,1]-right[...,2],left[...,2]-right[...,1]),-1)
   assert np.array_equal(dif[...,0],left[...,0]-right[...,0])
   q=tr.pop((*key,grp))
   chk(q,'sites delta minimum maximum recovery recovery_min recovery_max repair repair_min repair_max',[counts.sum(),*list(dif.sum((0,1))/u),*list(raw[:,:,n].sum((0,1)).ravel()/u)])
   chk(q,'UU UX UC XU XX XC CU CX CC',counts.ravel())
   if n==0:
    v=np.array([pct(j)for j in dif.transpose(2,0,1)])
    series[key]['triple']=v
    series[key].update(correct=v[0],minimum=v[1],maximum=v[2],recovery=pct(t1),repair=pct(t2))
    if k==1:
     for metric in ['correct','recovery','repair']:check(series[key][metric][0],a0[metric])
assert not tr
for key,q in bounds.items():
 c,r,m,p=key
 if m=='d3-momo':
  s=series[c,r,'d3',p]['triple']-series[c,r,'momo',p]['triple'][[0,2,1]]
  series[key].update(triple=s,correct=s[0],minimum=s[1],maximum=s[2])
  if c=='20':check(s[0,0],prior['/'.join(key[1:])]['correct'])
 v=series[key]['triple'][:,0]
 chk(q,'default minimum maximum',v)
 assert q['sign']==('positive'if v[1]>0 else 'negative'if v[2]<0 else 'ambiguous')
 if m!='d3-momo'and c in ('14.14','28.28'):series[key]['minus20']=series[key]['correct']-series['20',r,m,p]['correct']
arr=rows('effects');assert len(arr)==774 and len(series)==len(bounds)==184
err=[];meta=read('families')
assert sorted([v['size']for v in meta.values()])==[18,36,40,80,120,240,240]
for name,t in meta.items():
 entries=[q for q in arr if q['family']==name]
 assert len(entries)==t['size']
 z=np.array([series[cell(q,'cut region model contrast')][q['metric']] for q in entries])
 assert np.isfinite(z).all() and z.shape[1]==10001
 center=z[:,0];dev=np.std(z[:,1:],axis=1)
 use=dev>1e-10
 assert sum(use)==t['active']
 crit=np.quantile((np.abs(z[use,1:]-center[use,None])/dev[use,None]).max(0),.95)
 err.append(abs(t['critical']-crit))
 for mu,sig,ok,q in zip(center,dev,use,entries):
  err.extend([abs(float(q['estimate'])-mu),abs(float(q['sd'])-sig)])
  if ok:err.extend([abs(mu-sig*crit-float(q['lo'])),abs(mu+sig*crit-float(q['hi']))])
  else:assert not q['lo']and not q['hi']
assert max(err)<1e-9,max(err)
assert identities==2170
status=dict(identities=identities,lists=len(log),matches=sum(i['hits']for i in log),prior20_points=126,prior_conditional_mae=40,tiers=len(rows('by_size')),level_rows=len(rows('levels')),transition_rows=len(rows('transitions')),bounds=len(bounds),requested=len(arr),varying=sum(v['active']for v in meta.values()),max_error=float(max(err)),numpy=np.__version__,passed=True)
print(json.dumps(status))
