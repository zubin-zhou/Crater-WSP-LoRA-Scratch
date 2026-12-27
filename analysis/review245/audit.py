"""Independent replay from frozen edge lists. No fitting, threshold search, rematching across bands, or inferential tests."""
import csv, json, math, hashlib, statistics as st
from pathlib import Path
from fractions import Fraction as R
from collections import defaultdict
from itertools import product
from functools import lru_cache
J=Path(__file__).resolve().parent
D=J.parent
M=D/'more'
F=D/'replay'
def rd(f):return json.loads(f.read_bytes())
def rows(f):return list(csv.DictReader(f.read_text(encoding='utf-8-sig').splitlines()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(name,data):
 with (J/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader()
  for row in data:w.writerow({k:(round(float(v),8) if isinstance(v,(float,R))else v)for k,v in row.items()})
def refs(key):
 return rd(M/(key+'.json'))
assert __debug__
for k,h in rd(J/'inputs.json').items():assert sha(D/k)==h
ref=refs('ref');geo=refs('geometry')
def sizes(view):return [(130+35*i)/13 for i in view['template']]
# First get exact solutions of each nonempty connected component. Enumerate
# by reference vertex, pruning every branch that cannot maximize cardinality.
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
def stats_view(view,comps,d,mask,c):
 template=sizes(view)
 def counts(sol):
  selected=[(i,j) for i,j in sol if mask[j]]
  return (len(selected),sum(template[i]>=c for i,j in selected),sum(template[i]>=c and d[j]>=c for i,j in selected))
 choices={(0,0,0)}
 for _,_,_,opts in comps:
  vs={counts(o)for o in opts}
  choices={(n+a,m+b,k+e) for n,m,k in choices for a,b,e in vs}
 orig=counts(view['chosen']);assert orig in choices
 assert min(q[0]for q in choices)>0
 return orig,choices
def joint_limits(arm,idx):
 allpairs={(0,0)}
 for i in idx:
  opts=arm[i][1];allpairs={(n+a,m+b)for n,m in allpairs for a,b,_ in opts}
 return {R(m,n)for n,m in allpairs}
def list_limits(arm,idx):
 rates={R(0)}
 for i in idx:
  scores={R(m,n)for n,m,k in arm[i][1]}
  rates={a+b for a in rates for b in scores}
 return {q/len(idx)for q in rates}
def sumq(a,idx):
 n=sum(a[i][0][0] for i in idx)
 return R(sum(a[i][0][1]for i in idx),n)
def lstq(a,idx):return sum(sumq(a,[i])for i in idx)/len(idx)
def span(arr):return min(arr),max(arr)
def joint_pair(m,a,cm,ca,d,mask):
 # Join components at shared catalogue sites, keeping candidate IDs route-specific.
 table={}; seen=defaultdict(list)
 for k,(w,comps0) in enumerate(((m,cm),(a,ca))):
  used={}
  for i,j in w['edges']:used.setdefault(j,set()).add(i)
  # Some vertices can be absent from all optima. Recover all sites by graph traversal.
  bycand=defaultdict(set)
  for i,j in w['edges']:bycand[i].add(j)
  for u,(ns,nc,ne,opts)in enumerate(comps0):
   todo=[opts[0][0][1]];sites=set()
   while todo:
    j=todo.pop()
    if j in sites:continue
    sites.add(j)
    for i in used[j]:todo.extend(bycand[i]-sites)
   assert ns==len(sites)
   table[k,u]=(sites,nc,ne,opts)
   for j in sites:seen[j].append((k,u))
 waiting=set(table);nv=ne=nopt=0
 choices={(0,0)}
 def state(sol,sizes0):
  return {j:int(sizes0[i]>=20)+1 for i,j in sol if mask[j] and d[j]>=20}
 def contrast(mm,aa):
  common=set(mm)|set(aa)
  return tuple(sum(int(mm.get(j,0)==q and aa.get(j,0)==2)-int(mm.get(j,0)==2 and aa.get(j,0)==q) for j in common)for q in (0,1))
 while waiting:
  todo=[waiting.pop()];linked=set();sites=set()
  while todo:
   b=todo.pop();linked.add(b)
   for j in table[b][0]:
    sites.add(j)
    for key in seen[j]:
     if key in waiting:waiting.remove(key);todo.append(key)
  nv=max(nv,len(sites)+sum(table[b][1]for b in linked))
  ne=max(ne,sum(table[b][2]for b in linked))
  nopt=max(nopt,math.prod(len(table[b][3])for b in linked))
  nodes=sorted(linked);vals=set();ts=[sizes(m),sizes(a)]
  for pair in product(*(table[b][3]for b in nodes)):
   sol=[{},{}]
   for (k,_),record in zip(nodes,pair):sol[k].update(state(record,ts[k]))
   vals.add(contrast(*sol))
  choices={(r+i,c+j)for r,c in choices for i,j in vals}
 r,c=contrast(state(m['chosen'],sizes(m)),state(a['chosen'],sizes(a)))
 assert (r,c)in choices
 def span2(a):return min(a),max(a)
 return dict(vertices=nv,edges=ne,max_pairs=nopt,distinct_rc=len(choices),recovery=r,correction=c,
             **{k+t:v for k,arr in [('recovery',[x for x,y in choices]),('correction',[y for x,y in choices]),('sum',[x+y for x,y in choices]),('diff',[x-y for x,y in choices])]for t,v in zip(('_min','_max'),span2(arr))})
check_joint=[];loose=[];joint=[]; sing=[]; omit=[]
views_out=[];compare=[];retained=[];perlist=[]
for tol in (25,20):
 g=refs('graph%d'%tol)['items']
 for side in ['east','west']:
  obj=ref[side];d=obj['diameter'];ok=obj['complete'];mx=geo[side]['max_diameter']
  assert ok==[a<=b for a,b in zip(d,mx)]
  views={a:[v for z,k in product(range(5),range(2))for v in g['d3.%d.%d.%s.%s'%(z,k,a,side)]['views']]for a in 'MAVP'}
  comps={a:[enumerate_sets(w)for w in views[a]]for a in views}
  for a in comps:
   for ix,cs in enumerate(comps[a]):
    views_out.append(dict(tol=tol,strip=side,route=a,list_id=ix,edges=sum(z[2]for z in cs),matches=len(views[a][ix]['chosen']),max_vertices=max(z[0]+z[1]for z in cs),max_refs=max(z[0]for z in cs),max_candidates=max(z[1]for z in cs),max_edges=max(z[2]for z in cs),max_solutions_in_component=max(len(z[3])for z in cs),n_opt=math.prod(len(z[3])for z in cs)))
  for key,c,mask in [('all',20,ok),('low',10*math.sqrt(2),ok),('high',20*math.sqrt(2),ok),('common40',20,[i<40 and x>=40 for i,x in zip(d,mx)])]:
   if tol==20 and key!='all':continue
   n=sum(mask);large=sum(o and i>=c for o,i in zip(mask,d));target=R(large,n)
   records={a:[stats_view(q,r,d,mask,c)for q,r in zip(views[a],comps[a])]for a in views}
   hit={};indices=range(20)
   for a in records:
    x=records[a]
    hit[a]=[sum(fn(z[2]for z in q)for _,q in x)/20 for fn in [min,max]]
   means={a:sum(r[0][2]for r in x)/20 for a,x in records.items()}
   low=hit['A'][0]-hit['M'][1];hi=hit['A'][1]-hit['M'][0]
   retained.append(dict(tol=tol,strip=side,sample=key,cut_km=round(c,4),complete=n,upper_n=large,**means,delta=means['A']-means['M'],min_AM=low,max_AM=hi,min_AV=hit['A'][0]-hit['V'][1],max_AV=hit['A'][1]-hit['V'][0]))
   for a,arr in records.items():
    for i,(orig,ss) in enumerate(arr):
     possible={(m,n) for n,m,_ in ss}
     rect=set(product({m for m,n in possible},{n for m,n in possible}))
     check_joint.append(dict(tol=tol,strip=side,sample=key,list_id=i,route=a,count=len(possible),extra=len(rect-possible),paired_min=min(R(m,n)for m,n in possible),relaxed_min=min(R(m,n)for m,n in rect),paired_max=max(R(m,n)for m,n in possible),relaxed_max=max(R(m,n)for m,n in rect)))
   if key in ('all','common40'):
    for i in indices:
     joint.append(dict(tol=tol,strip=side,sample=key,list_id=i,**joint_pair(views['M'][i],views['A'][i],comps['M'][i],comps['A'][i],d,mask)))
    def errors2(a):return [[abs(R(m,n)-target)for n,m,_ in q]for _,q in records[a]]
    e1,e2=errors2('A'),errors2('V')
    x=[sumq(records['A'],[i])for i in indices]; y=[sumq(records['V'],[i])for i in indices]
    diffs=[abs(i-target)-abs(j-target)for i,j in zip(x,y)]
    sing.append(dict(tol=tol,strip=side,sample=key,MAE_change=100*st.mean(diffs),
        min_change=100*st.mean(min(i)-max(j)for i,j in zip(e1,e2)),max_change=100*st.mean(max(i)-min(j)for i,j in zip(e1,e2)),
        lo_wins=sum(max(i)<min(j)for i,j in zip(e1,e2)),wins=sum(z<0 for z in diffs),hi_wins=sum(min(i)<max(j)for i,j in zip(e1,e2)),ties=diffs.count(0)))
    if tol==25 and key=='all':
     for h in range(14):
      ixmask=[w and h!=z for w,z in zip(ok,obj['band'])]
      p=R(sum(o and i>=20 for o,i in zip(ixmask,d)),sum(ixmask))
      agents=[[stats_view(q,r,d,ixmask,20)for q,r in zip(views[a],comps[a])]for a in 'AV']
      def errs(x):return [abs(v-p)for v in joint_limits(x,indices)]
      u,z=agents;ea,ev=map(errs,agents)
      omit.append(dict(strip=side,excluded=h,ref=100*p,gap=100*(abs(sumq(u,indices)-p)-abs(sumq(z,indices)-p)),lower=100*(min(ea)-max(ev)),upper=100*(max(ea)-min(ev))))
   if key!='common40'and tol==25:
    stored=next(x for x in rows(F/'bounds/transitions.csv')if x['region']==side and x['model']=='d3'and x['contrast']=='A-M'and x['group']=='upper'and x['cut']==('%g'%float('%.2f'%c)))
    assert all(abs(v-float(stored[k]))<1e-7 for v,k in [(low,'minimum'),(hi,'maximum'),(means['A']-means['M'],'delta'),(large,'sites')])
   if key not in ('common40','all'):continue
   for tag,ix in [('contrast',range(0,20,2)),('vote',range(1,20,2)),('pooled',indices),('list',indices)]:
    # For list means, exact endpoints of the error difference via separate per-route feasible sums.
    if tag=='list' and (tol!=25 or side!='east' or key!='all'):continue
    fn=list_limits if tag=='list'else joint_limits
    rate=lstq if tag=='list'else sumq
    A,V=records['A'],records['V']
    qa,qv=rate(A,ix),rate(V,ix)
    Sa,Sv=fn(A,ix),fn(V,ix)
    ea=[abs(q-target)for q in Sa];ev=[abs(q-target)for q in Sv]
    diff=100*(abs(qa-target)-abs(qv-target));mi=100*(min(ea)-max(ev));ma=100*(max(ea)-min(ev))
    # Diagnostic only. Compare sharp bounds with those from a rectangular
    # relaxation that decouples all attainable numerators and denominators.
    def rect(arm):
     def edges(i):
      ss=arm[i][1]
      return sorted({n for n,m,k in ss}),sorted({m for n,m,k in ss})
     if tag=='list':
      feasible={R(0)}
      for i in ix:feasible={x+y for x in feasible for y in {R(m,n) for n,m in product(*edges(i))}}
      return span([abs(z/len(ix)-target)for z in feasible])
     den={0};num={0}
     for i in ix:
      n,m=edges(i)
      den={a+b for a in den for b in n};num={a+b for a in num for b in m}
     return span([abs(R(m,n)-target) for n,m in product(den,num)])
    aa,ab=rect(A);va,vb=rect(V)
    assert 100*(aa-vb)<=mi and 100*(ab-va)>=ma
    loose.append(dict(tol=tol,strip=side,sample=key,rule=tag,relaxed_lower=100*(aa-vb),lower=mi,upper=ma,relaxed_upper=100*(ab-va)))
    compare.append(dict(tol=tol,strip=side,sample=key,rule=tag,ref=100*target,LoRA=100*qa,scratch=100*qv,gap=diff,lower=mi,upper=ma,nA=len(Sa),nV=len(Sv)))
    if side=='east'and key=='all'and tol==25:
     check=next(row for row in rows(M/'ordering.csv')if row['aggregation']==tag)
     for k,z in [('gap',diff),('gap_min',mi),('gap_max',ma),('nA',len(Sa)),('nV',len(Sv))]:
      assert abs(float(z)-float(check[k]))<1e-7
   if key!='all':continue
   for a in ('A','V','M','P'):
    errors=[100*abs(sumq(records[a],[i])-target) for i in indices]
    perlist.append(dict(tol=tol,strip=side,arm=a,MAE=st.mean(errors),median=st.median(errors),closer_than_scratch=sum(v<abs(sumq(records['V'],[i])-target)*100 for i,v in enumerate(errors))))
write('components',views_out);write('retention',retained);write('fractions',compare);write('lists',perlist)
print('verified',len(views_out),len(retained),len(compare))

write('joint',joint);write('per_run',sing);write('omit',omit)
from statistics import mean
def rates(data,w):
 return {k:100*sum(map(sum,arr))/(w*len(arr)*sum(data['n']))for k,arr in data['hits'].items()}
r=refs('init')['Mars_W'];b=rates(dict(hits=r['hits']['d3'],n=r['n']),12)
assert round(b['A']-b['H'],2)==4.93 and round(b['P']-b['V'],2)==32.95
q=[]
for tiles in ('12','96'):
 for name,o in refs('cnn').items():
  res=rates(dict(hits=o['hits'][tiles],n=o['n']),24)
  q.append(dict(budget=tiles,body=name,**res))
small=[i for i in q if i['budget']=='12']
assert round(mean(i['D']-i['V']for i in small),2)==5.23
assert round(mean(i['D']-i['V']for i in small if i['body']!='mercury'),2)==1.70
write('cnn',q);write('west_init',[b])
print('Q1 and Q2 contrasts checked')

write('relaxation',loose)

write('pairs',check_joint)
# Check the main sensitivity claims and reconstruct the pooled transition ledger.
assert len(views_out)==320 and len(check_joint)==800 and len(loose)==19
assert all(z['extra']==0 for z in check_joint)
assert all(z['relaxed_lower']==z['lower'] and z['relaxed_upper']==z['upper'] for z in loose)
def find(data,**keys):
 x=[row for row in data if all(row[k]==v for k,v in keys.items())]
 assert len(x)==1
 return x[0]
def east(key,tag):
 return find(compare,strip='east',sample=key,rule=tag,tol=25)
assert east('all','pooled')['lower']<0<east('all','pooled')['upper']
assert east('all','list')['upper']<0
assert east('common40','pooled')['lower']>0
assert all(east('common40',t)['upper']<0 for t in ('contrast','vote'))
assert sum(z['lower']>0 for z in omit if z['strip']=='east')==1
assert sum(z['upper']<0 for z in omit if z['strip']=='east')==1
assert all(z['upper']<0 for z in omit if z['strip']=='west')
xx=[z for z in joint if z['tol']==25 and z['strip']=='east' and z['sample']=='all']
assert [max(z[k]for z in xx) for k in ('vertices','edges','max_pairs')]==[5,4,4]
assert [st.mean(z[k]for z in xx) for k in ('recovery','correction','sum_min','sum_max','diff_min','diff_max')]==[3.15,1.25,3.55,4.95,1.4,2.8]
assert sum(z['sum_min']>0 for z in xx)==17
ledger=[]
for side in ('east','west'):
 d=ref[side]['diameter'];ok=ref[side]['complete'];mx=geo[side]['max_diameter']
 for key,mask in [('all',ok),('common40',[10<=a<40 and x>=40 for a,x in zip(d,mx)])]:
  for a in 'MAVP':
   items=refs('graph25')['items']
   vv=[w for z,k in product(range(5),range(2))for w in items['d3.%d.%d.%s.%s'%(z,k,a,side)]['views']]
   n=sum(mask);big=sum(y and x>=20 for x,y in zip(d,mask))
   for tag,vs in [('contrast',vv[::2]),('vote',vv[1::2]),('pooled',vv)]:
    pairs=[(d[j],sizes(w)[i])for w in vs for i,j in w['chosen'] if mask[j]]
    h=len(pairs);m=sum(x>=20 for x,y in pairs)
    down=sum(x>=20>y for x,y in pairs);up=sum(y>=20>x for x,y in pairs)
    assert abs((m-down)/len(vs)-find(retained,tol=25,strip=side,sample=key)[a])<1e-7 if tag=='pooled'else True
    ledger.append(dict(strip=side,sample=key,arm=a,group=tag,complete=n,large=big,ref=100*big/n,hits=h,large_hits=m,
                      missed_large=big*len(vs)-m,up=up,down=down,retained=m-down,reported=m-down+up,share=100*(m-down+up)/h,
                      selection=100*(m/h-big/n),crossing=100*(up-down)/h))
z=find(ledger,strip='east',sample='all',arm='V',group='pooled')
assert [z[k] for k in ['hits','large_hits','missed_large','up','down','retained','reported']]==[404,136,484,4,26,110,114]
write('ledger',ledger)
assert (sum(d>=40 for side in ref for d in ref[side]['diameter']),sum(d>=40 and o for side in ref for d,o in zip(ref[side]['diameter'],ref[side]['complete'])))==(59,4)
intervals=refs('existing_intervals')
for row,lo,hi in [(intervals['original60_pp'],6.34,22.05),(intervals['count96_sites'][0],-1.52,10.32)]:
 assert [round(float(row[k]),2)for k in ['low','high']]==[lo,hi]
for key,cmp in [('init/Mars_W/d3/P-V',[32.95,25.87,40.02]),('gaps/mola/d3/A-H',[4.93,1.01,8.85])]:
 r=find(rows(F/'recomputed.csv'),key=key);assert [round(float(r['v%d'%i]),2)for i in (1,2,3)]==cmp
assert [round(float(row['pct']),2) for row in rows(M/'areas.csv')if row['region']=='east' and row['diameter']in ('10','20','40')]==[82.36,65.03,31.31]
print('Checked all joint counts, sensitivities, area and archived intervals.')
