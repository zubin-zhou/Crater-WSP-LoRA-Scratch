"""Audit the v37 paper on archived DINOv3 matches and paired training counts. Python >=3.9, standard library."""
import math, statistics as stat, json, csv, itertools, hashlib
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
assert __debug__
def read(n):return json.loads((D/n).read_bytes())
if (D/'hashes.json').is_file():
 for item,h in read('hashes.json').items():assert hashlib.sha256((D/item).read_bytes()).hexdigest()==h
def save(n,x):
 with (D/(n+'.csv')).open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]),lineterminator='\n');w.writeheader()
  for row in x:w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})
def agree(x,y):assert abs(x-float(y))<1e-7,(x,y)
def rate(h,n,w):
 assert len(h)==5
 return 100*sum(map(sum,h))/(5*w*sum(n))
target=read('targets.json')
cnn=read('cnn.json');body=[];iv=[]
for k in ('12','96'):
 tmp=[]
 for b,x in cnn.items():
  r={a:rate(h,x['n'],24) for a,h in x['hits'][k].items()}
  tmp.append(dict(tiles=k,body=b,**r,D_V=r['D']-r['V'],B_D=r['B']-r['D']))
 body.extend(tmp)
 for key in ('all','no_mercury'):
  avg={a:stat.mean(t[a]for t in tmp if key=='all'or t['body']!='mercury')for a in r}
  if key=='all':
   for a,z in avg.items():agree(z,target['rates']['multi/P/'+k+'/'+a])
  body.append(dict(tiles=k,body=key,**avg,D_V=avg['D']-avg['V'],B_D=avg['B']-avg['D']))
for b,x in read('init.json').items():
 for m,d in x['hits'].items():
  r={a:rate(h,x['n'],12)for a,h in d.items()}
  for a,z in r.items():agree(z,target['rates']['start/'+b+'/'+m+'/'+a])
  iv.append(dict(region=b,model=m,**r,P_V=r['P']-r['V'],P_A=r['P']-r['A'],A_H=r['A']-r['H']))
save('bodies',body);save('initialization',iv)
geometry=read('geometry.json');refs=read('ref.json')
def area(bands,diam):
 # Simpson quadrature for the area permitting an entirely contained circle.
 R=3396;rad=math.radians;r=diam/(2*R);a=b=0
 for north,width in bands:
  hi,lo,L=map(rad,[north,north-1,width])
  b+=L*(math.sin(hi)-math.sin(lo));hi-=r;lo+=r
  if hi<=lo:continue
  def f(x):
   return math.cos(x)*max(0,L-2*math.asin(math.sin(r)/math.cos(x)))
  h=(hi-lo)/100
  a+=h/3*(f(lo)+f(hi)+sum((4 if i%2 else 2)*f(lo+i*h)for i in range(1,100)))
 return b*R**2,a*R**2,100*a/b
areas=[]
for region,geo in geometry.items():
 for d in [0,10,20,30,40,50,60]:
  orig,aa,frac=area(geo['bands'],d)
  if not d:agree(frac,100)
  areas.append(dict(region=region,diameter=d,total_km2=orig,inside_km2=aa,pct=frac))
save('areas',areas)
def plus(a,b):return tuple(u+v for u,v in zip(a,b))
def total(it):return tuple(map(sum,zip(*it)))
def mix(t,n,L):
 hits,m,phat,kept=t;down=m-kept;up=phat-kept
 f=100*L/n;x=100*m/hits-f;y=100*(up-down)/hits;gap=100*phat/hits-f
 agree(gap,x+y)
 return dict(sites=n,large=L,ref=f,hits=hits,ref_large=m,down=down,up=up,pred_large=phat,retained=kept,pct=phat*100/hits,selection=x,crossing=y,gap=gap,opposite=int((m*n-L*hits)*(up-down)<0),closer=int(abs(phat*n-L*hits)<abs(m*n-L*hits)))
def feasible(e,inc):
 # Component DP. First optimize on the entire graph. Retain all attainable
 # (n,m,predicted_large,kept) on complete sites at maximum cardinality.
 adj=defaultdict(set);back=defaultdict(set)
 for i,j in e['edges']:adj[i].add(j);back[j].add(i)
 unseen=set(adj);allout={(0,0,0,0)};cnt=0
 while unseen:
  seed=unseen.pop();q=[seed];lp={seed}
  while q:
   i=q.pop()
   for j in adj[i]:
    for k in back[j]:
     if k in unseen:unseen.remove(k);q.append(k);lp.add(k)
  st={(frozenset(),(0,0,0,0))}
  for i in sorted(lp):
   st|={(used|{j},plus(t,inc(i,j)))for used,t in st for j in adj[i]-used}
  mx=max(len(used)for used,t in st);cnt+=mx
  outs={t for used,t in st if len(used)==mx}
  allout={plus(t,a)for t in allout for a in outs}
 assert cnt==len(e['chosen'])
 return allout
def compute(e,d,ok,c):
 est=[10+70*k/26 for k in e['template']]
 def inc(i,j):
  if not ok[j]:return (0,0,0,0)
  a=int(d[j]>=c);b=int(est[i]>=c)
  return (1,a,b,a*b)
 ij=e['chosen']
 assert len(set(i for i,j in ij))==len(set(j for i,j in ij))==len(ij)and all(p in e['edges']for p in ij)
 return total(inc(*p)for p in ij),inc
possibilities={};lists=[];summary=[];sub=[];estimates={};drops=[];draws=[]
for tol in (25,20):
 X=read('graph%d.json'%tol)['items']
 for region in ['east','west']:
  ref=refs[region];d=ref['diameter'];band=ref['band'];ok=ref['complete'];mx=geometry[region]['max_diameter']
  assert ok==[a<=b for a,b in zip(d,mx)]
  ok40=[a<40 and m>=40 for a,m in zip(d,mx)]
  for arm in ('V','M','A','P','H','A0'):
   key=dict(tol=tol,region=region,arm=arm)
   views={(z,k,j):X['d3.%s.%s.%s.%s'%(z,k,arm,region)]['views'][j]for z,k,j in itertools.product(range(5),range(2),range(2))}
   for name,mask,c in [('main',ok,20),('below40',[o and v<40 for o,v in zip(ok,d)],20),('common40',ok40,20),('cut14',ok,10*math.sqrt(2)),('cut28',ok,20*math.sqrt(2))]+[('omit_band_%02d'%i,[o and b!=i for o,b in zip(ok,band)],20)for i in range(14)]:
    n=sum(mask);L=sum(a and b>=c for a,b in zip(mask,d))
    if name=='main':
     group=[];combos={(0,0)};lo=hi=0;items={}
     for (z,k,j),e in views.items():
      raw,inc=compute(e,d,mask,c);items[z,k,j]=raw
      b=mix(raw,n,L);options=feasible(e,inc);assert raw in options
      lo+=min(t[3]for t in options);hi+=max(t[3]for t in options)
      combos={(a+t[0],l+t[2])for a,l in combos for t in options}
      gs=[mix(t,n,L) for t in options]
      group.append(dict(**key,draw=z,split=k,view=j,**b,choices=len(gs),min_gap=min(o['gap']for o in gs),max_gap=max(o['gap']for o in gs),always_closer=min(o['closer']for o in gs),ever_closer=max(o['closer']for o in gs)))
      possibilities[tol,region,arm,z,k,j]=group[-1],options
     lists.extend(group)
     vals=[abs(t['gap'])for t in group];allmix=mix(total(items.values()),n,L)
     row=dict(**key,**allmix,kept_avg=allmix['retained']/20,kept_min=lo/20,kept_max=hi/20,min_pct=min(100*m/h for h,m in combos),max_pct=max(100*m/h for h,m in combos),equal_pct=stat.mean(t['pct'] for t in group),median_abs_gap=stat.median(vals),mae=stat.mean(vals),min_abs=min(vals),max_abs=max(vals),opposite_lists=sum(t['opposite'] for t in group),closer_lists=sum(t['closer']for t in group),always_closer=sum(t['always_closer']for t in group),ever_closer=sum(t['ever_closer']for t in group))
     summary.append(row);estimates[tol,region,arm]=row
     for place,label,N in [(0,'draw',5),(1,'split',2),(2,'view',2)]:
      for val in range(N):
       for mode in ('keep','drop')if place==0 else ('keep',):
        tt=[t for k,t in items.items()if (k[place]==val)==(mode=='keep')]
        draws.append(dict(**key,subset=mode+'_'+label,value=val,lists=len(tt),**mix(total(tt),n,L)))
     if tol==25:
      check=next(z for z in target['composition']if z['region']==region and z['route']==arm)
      for a,b in zip(('hits','pred_large','selection','crossing','gap','min_pct','max_pct'),('hits','pred_large','composition','crossing','gap','low','high')):agree(row[a],check[b])
    else:
     result=mix(total(compute(e,d,mask,c)[0]for e in views.values()),n,L)
     (drops if name.startswith('omit') else sub).append(dict(**key,subset=name,cut=c,**result))
gains=[]
for t in target['counts']:
 r=t['region'];u,v=t['pair'].split('-')
 a=estimates[25,r,u];b=estimates[25,r,v]
 z=[a['kept_avg']-b['kept_avg'],a['kept_min']-b['kept_max'],a['kept_max']-b['kept_min']]
 for x,y in zip(z,['G_base','G_min','G_max']):agree(x,t[y])
 gains.append(dict(region=r,pair=t['pair'],mean=z[0],low=z[1],high=z[2]))
for k,data in [('lists',lists),('summary',summary),('sensitivity',sub),('omit_band',drops),('by_fit',draws),('gain',gains)]:save(k,data)
print('Verified',len(lists),'list views including both tolerances;',len(body),'body rows;',len(iv),'start rows;',len(gains),'gain ranges.')

# Pool only within the same detector. Diagnostic on the same 10 fitted masks.
strata=[];paired=[];comparison=[]
for tol,region in itertools.product((25,20),('east','west')):
 for name,ix in [('contrast',(0,)),('vote',(1,)),('pooled',(0,1))]:
  rows={};perarm={}
  for arm in ('V','M','A','P','H','A0'):
   parts=[(row,poss) for (t,r,a,z,k,j),(row,poss) in possibilities.items()if t==tol and r==region and a==arm and j in ix]
   perarm[arm]=parts
   assert len(parts)==10*len(ix)
   n,L=parts[0][0]['sites'],parts[0][0]['large']
   vals={(0,0)}
   for l,ps in parts:vals={(b+t[0],m+t[2])for b,m in vals for t in ps}
   ratios=[100*m/h for h,m in vals];devs=[abs(x-100*L/n) for x in ratios]
   lower,upper=[stat.mean(fn(t[3]for t in ps)for l,ps in parts)for fn in (min,max)]
   calc=mix(total(tuple(l[key]for key in ('hits','ref_large','pred_large','retained')) for l,ps in parts),n,L)
   eq=[100*stat.mean(fn(t[2]/t[0]for t in ps)for l,ps in parts)for fn in (min,max)]
   rows[arm]=dict(tol=tol,region=region,detector=name,arm=arm,lists=len(parts),**calc,
    p_lo=min(ratios),p_hi=max(ratios),abs_lo=min(devs),abs_hi=max(devs),equal_lo=eq[0],equal_hi=eq[1],retain_avg=calc['retained']/len(parts),retain_lo=lower,retain_hi=upper)
   strata.append(rows[arm])
  for a,b in [('A','M'),('A','V'),('M','V'),('P','A'),('A','H')]:
   ds=[];lb=[];ub=[]
   for (x,u),(y,v) in zip(perarm[a],perarm[b]):
    assert (x['draw'],x['split'],x['view'])==(y['draw'],y['split'],y['view'])
    ds.append(x['retained']-y['retained'])
    lb.append(min(t[3]for t in u)-max(t[3]for t in v))
    ub.append(max(t[3]for t in u)-min(t[3]for t in v))
   paired.append(dict(tol=tol,region=region,detector=name,pair=a+'-'+b,lists=len(ds),wins=sum(t>0 for t in ds),ties=ds.count(0),losses=sum(t<0 for t in ds),always_wins=sum(t>0 for t in lb),ever_wins=sum(t>0 for t in ub),gain=stat.mean(ds),gain_lo=stat.mean(lb),gain_hi=stat.mean(ub)))
   x,y=rows[a],rows[b]
   comparison.append(dict(tol=tol,region=region,detector=name,pair=a+'-'+b,difference_abs=abs(x['gap'])-abs(y['gap']),min_diff=x['abs_lo']-y['abs_hi'],max_diff=x['abs_hi']-y['abs_lo']))
for n,x in [('detectors',strata),('paired',paired),('abs_difference',comparison)]:save(n,x)
# The two detectors give two measurements of the same ten fitted masks.
# Use common weights without assuming two detector outputs are independent.
weight=[]
for tol,region in itertools.product((25,20),('east','west')):
 spans={}
 for arm in ('V','M','A','P','H','A0'):
  a,b,p=[x for x in strata if x['tol']==tol and x['region']==region and x['arm']==arm]
  assert [x['detector']for x in (a,b,p)]==['contrast','vote','pooled']
  ref=p['ref'];w=a['hits']/p['hits']
  eq=(a['pct']+b['pct'])/2;cw=(w-.5)*(a['pct']-b['pct'])
  agree(eq+cw,p['pct'])
  f=estimates[tol,region,arm]
  spans[arm]=[]
  for coding,z,low,high in [('hit',p['pct'],p['p_lo'],p['p_hi']),('detector',eq,(a['p_lo']+b['p_lo'])/2,(a['p_hi']+b['p_hi'])/2),('list',f['equal_pct'],p['equal_lo'],p['equal_hi'])]:
   assert low-1e-9<=z<=high+1e-9
   spans[arm].append((low,high))
   weight.append(dict(tol=tol,region=region,arm=arm,weighting=coding,pct=z,ref=ref,gap=z-ref,low=low,high=high,contrast_hit_weight=w,hit_minus_detector=cw))
 if tol==25 and region=='east':
  for i in (1,2):
   low,hi=spans['A'][i];vl,vh=spans['V'][i]
   assert vl<=vh<ref and max(abs(x-ref) for x in (low,hi))<ref-vh
  for v in ('contrast','vote'):
   ck=next(t for t in comparison if t['tol']==tol and t['region']==region and t['detector']==v and t['pair']=='A-V')
   assert ck['max_diff']<0
save('weights',weight)
# Threshold check on the two eastern sites. Both center and size tolerances change.
grid=[10+70*k/26 for k in range(27)]
edge=max(v for v in grid if v<20)
out=[]
for r in ('east','west'):
 g=refs[r]
 for i,(d,b,o) in enumerate(zip(g['diameter'],g['band'],g['complete'])):
  if o and d>=20 and edge/.8<d<=edge/.75:
   out.append(dict(region=r,site=i,band=b,diameter=d,grid_threshold20=edge/.8,grid_threshold25=edge/.75,margin_above20=d-edge/.8))
assert len({x['band']for x in out if x['region']=='east'})==1
assert sum(x['region']=='east' for x in out)==2
save('boundary',out)
# Replicate gains using site identities. U=unmatched X=down-crossing C=retained.
def status(e,ids):
 m={j:grid[e['template'][i]]for i,j in e['chosen']}
 return {i:'U' if i not in m else 'C'if m[i]>=20 else 'X' for i in ids}
dec=[];log={}
for tol in (25,20):
 X=read('graph%d.json'%tol)['items']
 for r in ('east','west'):
  g=refs[r]
  ids={i for i,(o,d) in enumerate(zip(g['complete'],g['diameter'])) if o and d>=20}
  for name,jj in [('contrast',(0,)),('vote',(1,)),('pooled',(0,1))]:
   for a,b in [('A','M'),('A','V'),('M','V'),('P','A')]:
    cells=defaultdict(int)
    for z,k,j in itertools.product(range(5),range(2),jj):
     def resp(arm):
      return status(X[f'd3.{z}.{k}.{arm}.{r}']['views'][j],ids)
     x=resp(a);y=resp(b)
     if name=='pooled'and a=='A'and b=='M':
      for i in ids:log[tol,r,i,z,k,j]=y[i]+x[i]
     for i in ids:cells[y[i]+x[i]]+=1
    size=10*len(jj);rec=(cells['UC']-cells['CU'])/size;cor=(cells['XC']-cells['CX'])/size
    row=next(t for t in paired if t['tol']==tol and t['region']==r and t['detector']==name and t['pair']==a+'-'+b)
    if row is not None:agree(rec+cor,row['gain'])
    dec.append(dict(tol=tol,region=r,detector=name,pair=a+'-'+b,lists=size,net_recovery=rec,net_correction=cor,gain=rec+cor,**{k:cells[k]for k in ('UC','CU','XC','CX')}))
save('components',dec)
with (D/'tracks.csv').open(encoding='utf8')as f:tracks=list(csv.DictReader(f))
tr={}
for row in tracks:
 key=(row['region'],*[int(row[t])for t in ['site','draw','split','detector']])
 val=row['M']+row['A'];c=row['condition']
 if c in ('base','both'):assert log[(25 if c=='base'else 20,)+key]==val
 if key[0]=='east':tr[c,key]=val
for policy in ('center','diameter','both'):
 keys=[k for c,k in tr if c=='base']
 pairs=[(tr['base',k],tr[policy,k])for k in keys]
 assert len(keys)==40 and all((a=='C')==(b=='C') for u,v in pairs for a,b in zip(u,v))
 assert pairs.count(('XC','UC'))==(0 if policy=='center' else 14)
 assert pairs.count(('CX','CU'))==(0 if policy=='center' else 1)
print('Verified site transitions and 80 correctness decisions per intervention.')
