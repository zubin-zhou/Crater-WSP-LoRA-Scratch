"""Independent verification by propagating candidate assignments within each latitude band."""
from pathlib import Path
import numpy as np,hashlib,sys,json,csv,itertools,collections
if not __debug__:raise RuntimeError('Keep assertions enabled.')
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/n).read_bytes())
geo=read('ref.json')
graphs=[read('graph'+t+'.json')['items']for t in ('25','20')]
assert set(graphs[0])==set(graphs[1])
arms=['M','A','V','H','P','A0']
pairs=['A-M','A-V','M-V','A-H','H-M','P-A','P-A0']
axes=(10*2**.5,20,20*2**.5)
def states(entry,band,d,ix):
 # Process candidates one at a time, storing ternary occupancy bit masks.
 local={j:i for i,j in enumerate(ix)}
 links=collections.defaultdict(list)
 for a,j in entry['edges']:
  if j in local:links[a].append(local[j])
 selected={local[j]:a for a,j in entry['chosen']if j in local}
 tpl=entry['template']
 def code(a):return sum(10+70*tpl[a]/26>=x for x in axes)
 goal=len(selected);out={(-1,)*len(ix)}
 for cnt,(a,slots) in enumerate(links.items()):
  must=goal-len(links)+cnt+1;f=set()
  for v in out:
   m=len(ix)-v.count(-1)
   if m>=must:f.add(v)
   for idx in slots:
    if v[idx]==-1:f.add(v[:idx]+(code(a),)+v[idx+1:])
  out=f
 assert all(len(ix)-v.count(-1)==goal for v in out)
 raw=tuple(code(selected[k])if k in selected else -1 for k in range(len(ix)))
 assert raw in out
 vv=np.array([raw]+sorted(out-{raw}))
 return np.stack([np.where(vv<0,0,1+((vv>i)==(d[ix]>=x))) for i,x in enumerate(axes)],axis=1)
def flow(a,b):
 # [baseline status,alternative status] encoded from scratch
 return np.stack([np.array([[0,0,1],[0,0,0],[-1,0,0]])[a,b],np.array([[0,0,0],[0,0,1],[0,-1,0]])[a,b]],-1)
def group(d,ok,tol):
 m=ok&(d>=20);near=m&(d<20/(1-tol));f=lambda u:m&(d<=(10+70*3/26)/(1-u))
 c=f(.20);v=f(.25);k=f(tol)
 return np.stack([ok,m,k,m&~k,c,v&~c,m&~v,near,m&~near,ok&(d>=axes[0]),ok&(d>=axes[2])])
def save(n,rows):
 with (D/n).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def events(states):return np.array([['0','0','R+'],['0','0','C+'],['R-','C-','0']])[states[0],states[1]]
change=[];checkcounts=collections.Counter();site=[];seq={};codes=['R+','R-','C+','C-','0']
for t,graph in zip(['25','20'],graphs):
 b=np.load(D/('blocks'+t+'.npz'),allow_pickle=False)
 for r,g in geo.items():
  d=np.array(g['diameter']);bands=np.array(g['band']);ok=np.array(g['complete'])
  gs=group(d,ok,int(t)/100)
  assert np.array_equal(gs,b[r+'/ids'])
  M={pair:np.zeros_like(b[r+'/metrics/'+pair])for pair in pairs}
  S={u:np.zeros_like(b[r+'/support/'+u])for u in arms}
  original=np.zeros((2,20,len(d)),int)
  for z,q,k in itertools.product(range(5),range(2),range(2)):
   lists={}
   for u in arms:
    tag=f'd3.{z}.{q}.{u}.{r}'
    a=graph[tag]['views'][k]
    assert graph[tag]['cache']==graphs[0][tag]['cache']
    assert all(a[key]==graphs[0][tag]['views'][k][key]for key in ('K','bins','digest'))
    checkcounts[t+'lists']+=1
    by=collections.defaultdict(set)
    for i,j in a['edges']:
     by[i].add(bands[j])
    assert all(len(v)==1 for v in by.values())
    hit=set(j for i,j in a['edges']if gs[1,j]and a['template'][i]<4)
    for j in hit:S[u][z,j,0]+=1
    lists[u]=a
   for l in range(14):
    ix=np.where(bands==l)[0]
    if not len(ix):continue
    paths={u:states(lists[u],l,d,ix)for u in arms}
    for u,x in paths.items():
     S[u][z,ix,1]+=gs[1,ix]&(x[:,1,:]==1).any(0)
     S[u][z,ix,2]+=gs[1,ix]&(x[0,1,:]==1)
    for i,u in enumerate(['M','A']):original[i,z*4+q*2+k,ix]=paths[u][0,1]
    for p in pairs:
     x,y=p.split('-')
     m=flow(paths[y][:,None],paths[x][None,:]).reshape(-1,3,len(ix),2)
     a0=np.einsum('jgnt,gn->jgt',m[:,[1]*9+[0,2]],gs[:,ix].astype(int))
     R,C=a0[...,0],a0[...,1]
     v=np.stack([R+C,R,C,R-C],axis=-1)
     M[p][z,l]+=np.stack([v[0],v.min(0),v.max(0)],axis=-1)
     checkcounts['pairs_bands']+=1
  for p,m in M.items():
   assert np.array_equal(m,b[r+'/metrics/'+p]),(t,r,p)
   checkcounts['integers']+=m.size
  for u,m in S.items():assert np.array_equal(m,b[r+'/support/'+u])
  seq[r,t]=original
  for j in np.where(gs[1])[0]:
   e=events(original[:,:,j])
   row=dict(region=r,tol=t,site=int(j),band=int(bands[j]),diameter=d[j],stratum='common'if gs[4,j]else('lost'if gs[5,j]else'never'),can=int(gs[2,j]))
   for code in codes:row[code]=int((e==code).sum())
   for key,arm in enumerate(['M','A']):
    for code,state0 in enumerate(['U','X','C']):row[arm+state0]=int((original[key,:,j]==code).sum())
   site.append(row)
  if t=='20':
   for h in [1,4,5,6]:
    a=events(seq[r,'25'][:,:,gs[h]]);c=events(original[:,:,gs[h]])
    assert a.size==20*gs[h].sum()
    for code in codes:
     row=dict(region=r,group=str(b['names'][h]),prior=code)
     for new in codes:row[new]=int(((a==code)&(c==new)).sum())
     change.append(row)
save('relabel.csv',change);save('sites.csv',site)
print(json.dumps(checkcounts))
