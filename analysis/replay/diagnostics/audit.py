"""Review-only diagnostics on frozen predictions. No training or new data."""
import os,itertools,json,csv,runpy,hashlib,sys
from pathlib import Path
from collections import defaultdict,Counter
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
assert __debug__
D=Path(__file__).resolve().parent
def rd(n):return json.loads((D/n).read_bytes())
def csvread(n):
 with (D/n).open(encoding='utf8')as f:return list(csv.DictReader(f))
def write(n,rows):
 with (D/n).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for name,h in rd('inputs.json').items():assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h,name
lib=runpy.run_path(str(D/'audit_matches.py'))
raw=rd('graph25.json')['items'];sm=rd('graph20.json')['items']
flag=rd('flags.json')['center_diameter_bits']
refs=rd('ref.json');grid=np.linspace(10,80,27)
checks={(x['region'],x['tol'],x['pair'],x['group']):x for x in csvread('contrasts.csv')}
saved={(x['region'],int(x['site']),int(x['draw']),int(x['split']),int(x['detector'])):x for x in csvread('opportunity_events.csv')}
def match(E,n,m):
 # Stable order from the frozen feasibility graph. Keep excluded sites in play.
 nb=defaultdict(list)
 for p,i in E:nb[p].append(i)
 own={}
 def augment(p,seen):
  for i in nb[p]:
   if i in seen:continue
   seen.add(i)
   if i not in own or augment(own[i],seen):own[i]=p;return True
  return False
 for p in sorted(nb):augment(p,set())
 a,b=zip(*E)
 mat=csr_matrix((np.ones(len(E)),(a,b)),shape=(m,n))
 assert len(own)==len(set(own.values()))==int(np.sum(maximum_bipartite_matching(mat,perm_type='column')>=0))
 return own
def state(pairs,y,d,sel):
 return {i:('U' if i not in pairs else ('C'if (y[pairs[i]]>=20)==(d[i]>=20) else 'X')) for i in sel}
names=['base','center','diameter','both']
arms=['M','A','V','P','H','A0']
report=[];tracks=[];inventory=[];verified=0
for r in ['east','west']:
 d=np.array(refs[r]['diameter']);c=np.array(refs[r]['complete'],bool)
 n=len(d);full=set(np.flatnonzero(c));upper=set(np.flatnonzero(c&(d>=20)))
 eligible=lambda t:lib['crossing_sites'](d,c,grid,20,t)
 both=eligible(.2);can=eligible(.25);lost=can-both
 masks={'upper':upper,'can':can,'common':both,'lost':lost,'never':upper-can}
 for a in arms:
  inv=Counter()
  for z,k,v in itertools.product(range(5),range(2),range(2)):
   g=raw[f'd3.{z}.{k}.{a}.{r}']['views'][v]
   candidates=sum(g['bins'][4:])
   y=grid[g['template']]
   m={i:p for p,i in g['chosen']}
   cnt=Counter(('large'if d[i]>=20 else 'small')+('_L'if y[p]>=20 else '_S')if i in full else ('partial_L'if y[p]>=20 else 'partial_S')for i,p in m.items())
   num_assigned=sum(u for t,u in cnt.items() if t.endswith('_L'))
   cnt.update({'unassigned_L':candidates-num_assigned,'proposals_L':candidates,'proposals_S':g['K']-candidates,'unassigned_S':g['K']-candidates-len(m)+num_assigned})
   assert min(cnt.values())>=0 and sum(cnt.values())==2*g['K']
   inv.update(cnt)
  cols=('large_L','large_S','small_L','small_S','partial_L','partial_S','unassigned_L','unassigned_S','proposals_L','proposals_S')
  row=dict(region=r,route=a,ref_large=len(upper),ref_complete=len(full),**{q:inv[q]/20 for q in cols})
  row['ref_large_pct']=100*len(upper)/len(full)
  row['retained_large_pct']=100*inv['large_L']/sum(inv[q] for q in cols[:4])
  row['assigned_large_pct']=100*(inv['large_L']+inv['small_L'])/sum(inv[q] for q in cols[:4])
  row['large_hit_pct']=100*(inv['large_L']+inv['large_S'])/20/len(upper)
  row['small_hit_pct']=100*(inv['small_L']+inv['small_S'])/20/(len(full)-len(upper))
  inventory.append(row)
 for code,policy in enumerate(names):
  cond=defaultdict(list)
  for z,k,v in itertools.product(range(5),range(2),range(2)):
   edges={};st={}
   for a in arms:
    key=f'd3.{z}.{k}.{a}.{r}'
    g=raw[key]['views'][v];y=grid[g['template']]
    ff=list(map(int,flag[key][v]))
    assert len(ff)==len(g['edges'])
    E=[(p,i)for (p,i),b in zip(g['edges'],ff) if b&code==code]
    assert all((abs(y[p]-d[i])<=d[i]*.2)==bool(b&2) for (p,i),b in zip(g['edges'],ff))
    m=match(E,n,len(y))
    if code in [0,3]:
     baseline=(raw if code==0 else sm)[key]['views'][v]
     relabel={p:j for j,p in enumerate(sorted(set(p for p,i in E)))}
     assert [[relabel[p],i]for p,i in E]==baseline['edges']
     assert [[relabel[m[i]],i] for i in sorted(m)]==baseline['chosen']
     verified+=1
    edges[a]={(i,p):int(y[p]>=20)for p,i in E}; st[a]=state(m,y,d,upper)
   for i in sorted(lost):
    b=saved[r,i,z,k,v]
    if code in [0,3]:assert all(b[('25' if code==0 else '20')+a]==st[a][i]for a in ['M','A'])
    tracks.append(dict(region=r,condition=policy,site=i,draw=z,split=k,detector=v,M=st['M'][i],A=st['A'][i]))
   for pair in ['A-M','P-A','P-A0','A-H','H-M','A-V','M-V']:
    alt,base=pair.split('-')
    for name,ids in masks.items():
     if pair not in ('A-M','P-A','P-A0') and name!='upper':continue
     if code in [1,2] and pair not in ('A-M','P-A'):continue
     h=Counter(st[base][i]+st[alt][i] for i in ids)
     R=h['UC']-h['CU'];C=h['XC']-h['CX']
     orig=[R+C,R,C,R-C]
     restricted=[lib['eligible_edges'](edges[a],ids) for a in [base,alt]]
     b=lib['paired'](n,ids,*restricted)
     ext=np.array([b[t]for t in ['gain','recovery','correction','balance']])
     assert np.all(ext[:,0]<=orig) and np.all(ext[:,1]>=orig)
     cond[pair,name].append(np.column_stack([orig,ext]))
  for (pair,name),obs in cond.items():
   assert len(obs)==20
   x=np.stack(obs).mean(0)
   rec={q+'_'+u:x[i,j] for i,q in enumerate('GRCB') for j,u in enumerate(['base','min','max'])}
   if code in [0,3] and not (code==3 and name=='can'):
    expected=checks[r,'25' if code==0 else '20',pair,name]
    assert all(abs(float(expected[q])-v)<1e-9 for q,v in rec.items()),(r,pair,name)
   report.append(dict(region=r,condition=policy,pair=pair,group=("eligible25" if name=="can" else name),n=len(masks[name]),**rec))
assert verified==480
write('bounds.csv',report);write('tracks.csv',tracks);write('inventory.csv',inventory)
changes=[]
for r in ('east','west'):
 by={}
 for t in tracks:
  if t['region']==r:by[t['condition'],t['site'],t['draw'],t['split'],t['detector']]=t['M']+t['A']
 for c in names[1:]:
  pairs=[(w,by[(c,)+k[1:]])for k,w in by.items()if k[0]=='base']
  changed=sum((a=='C')!=(b=='C')for w,y in pairs for a,b in zip(w,y))
  t=Counter(pairs)
  changes.append(dict(region=r,policy=c,decisions=2*len(pairs),changed_correct=changed,positive=t['XC','UC'],reverse=t['CX','CU'],all_events=sum(i!=j for i,j in pairs),same_as_both=sum(y==by[('both',)+k[1:]] for k,y in by.items()if k[0]==c)))
write('changes.csv',changes)
print(json.dumps(dict(verified_assignments=verified,bounds_rows=len(report),diagnostics=changes)))
