from pathlib import Path
from collections import defaultdict
import math,csv,hashlib,json,itertools
root=Path(__file__).resolve().parent
D=root.parent/'more'
def rd(n):return json.loads((D/n).read_bytes())
for f,h in rd('hashes.json').items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h
src=(D/'audit.py').read_text(encoding='utf8')
assert hashlib.sha256((D/'audit.py').read_bytes()).hexdigest()=='0135b84eb772aec8fe886bb8d963cfb66bf4f74559d24ab4003376aa965ec459'
exec(src[src.index('def area('):src.index('areas=[]')])
exec(src[src.index('def plus('):src.index('def compute(')])
def save(n,items):
 with (root/n).open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
rows=[];logs=[]
for tol in [25,20]:
 graph=rd('graph%d.json'%tol)['items']
 for region in ['east','west']:
  geo=rd('geometry.json')[region];refs=rd('ref.json')[region];d=refs['diameter']
  mask=[10<=a<40 and b>=40 for a,b in zip(d,geo['max_diameter'])]
  area_km2=area(geo['bands'],40)[1];scale=1e6/area_km2
  counts=[sum(o and (a>=20)==b for o,a in zip(mask,d)) for b in (0,1)]
  assert region!='east' or counts==[35,17]
  for arm in 'MAVP':
   sub=[]
   for draw,split,det in itertools.product(range(5),range(2),range(2)):
    e=graph[f'd3.{draw}.{split}.{arm}.{region}']['views'][det]
    def inc(i,j):
     if not mask[j]:return (0,0,0,0)
     x=10+70*e['template'][i]/26
     return (int(x<20),int(20<=x<40),int(x>=40),int(x<40 and (x>=20)==(d[j]>=20)))
    chosen=total(inc(i,j) for i,j in e['chosen'])
    opt=feasible(e,inc);assert chosen in opt
    vals={}
    for ix,name in enumerate(['small','large','overflow','correct','inrange']):
     f=lambda t:t[ix] if ix<4 else sum(t[:2])
     vals.update({name:f(chosen),name+'_min':min(map(f,opt)),name+'_max':max(map(f,opt))})
    logs.append(dict(tol=tol,region=region,arm=arm,draw=draw,split=split,det=det,**vals));sub.append(vals)
   avg={k:sum(x[k] for x in sub)/20 for k in sub[0]}
   n=sum(counts)
   rows.append(dict(tol=tol,region=region,arm=arm,km2=round(area_km2,3),refS=counts[0],refL=counts[1],refSd=round(counts[0]*scale,3),refLd=round(counts[1]*scale,3),small_d=round(avg['small']*scale,3),large_d=round(avg['large']*scale,3),gap_pct=round(100*(avg['inrange']/n-1),3),ref_share=round(100*counts[1]/n,3),share=round(100*avg['large']/avg['inrange'],3),**avg))
save('density.csv',rows);save('lists.csv',logs)
