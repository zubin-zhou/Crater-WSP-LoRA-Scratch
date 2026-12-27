"""Independent solver and composition check on the same matched lists."""
from pathlib import Path
import hashlib,sys,json,csv,tempfile,shutil,subprocess,runpy
from collections import defaultdict
from fractions import Fraction
import numpy as np
D=Path(__file__).resolve().parent
assert __debug__
def rd(n):return json.loads((D/n).read_bytes())
def rows(n):return list(csv.DictReader((D/n).read_text(encoding='utf8').splitlines()))
ref=rd('ref.json'); flags=rd('flags.json')['center_diameter_bits']
solver=runpy.run_path(str(D/'solve.py'))
def independently_match(view,bits,chosen):
 nb=defaultdict(list);arcs=[]
 for (p,i),x in zip(view['edges'],bits):
  if int(x)&chosen==chosen:
   nb[p].append(i);arcs.append([p,i])
 # Iterative DFS in rank order. Parent links update the augmenting path.
 owner={}
 for root in sorted(nb):
  parent={};seen=set();todo=[(root,iter(nb[root]))]
  while todo:
   p,items=todo[-1];j=next(items,None)
   if j is None:
    todo.pop();continue
   if j in seen:continue
   seen.add(j)
   if j not in owner:
    owner[j]=p
    while p!=root:
     p,j=parent[p]
     owner[j]=p
    break
   child=owner[j];parent[child]=(p,j)
   todo.append((child,iter(nb[child])))
 if not chosen:assert sorted([[p,i] for i,p in owner.items()])==sorted(view['chosen'])
 view['edges']=arcs;view['chosen']=[[p,i]for i,p in owner.items()]
def ratio_bound(sets,sgn):
 value=Fraction(0)
 for _ in range(100):
  choice=[max(s,key=lambda u:sgn*(u[0]*value.denominator-u[1]*value.numerator)) for s in sets]
  a,b=map(sum,zip(*choice))
  assert b>0
  other=Fraction(a,b)
  if other==value:return float(value)*100
  value=other
 raise AssertionError
sets=defaultdict(list);check=defaultdict(int)
def contributions(s,ids,d,ok):
 return int(np.sum(ok[ids]&(((s==1)&(d[ids]<20))|((s==2)&(d[ids]>=20))))),int(np.sum(ok[ids]&(s>0)))
for key,item in rd('graph25.json')['items'].items():
 _,_,_,u,r=key.split('.')
 d=np.array(ref[r]['diameter']);ok=np.array(ref[r]['complete'],bool)
 bands=np.array(ref[r]['band'])
 group=solver['groups'](d,ok,.25)
 for entry in item['views']:
  independently_match(entry,'3'*len(entry['edges']),0)
  st,parts,_=solver['solve_one'](entry,d,bands,ok,group,.25)
  keep=np.ones(len(d),bool)
  for ids,options in parts:
   keep[ids]=False
   sets[r,u].append(set(contributions(op[1],ids,d,ok)for op in options))
  sets[r,u].append([contributions(st[1,keep],np.where(keep)[0],d,ok)])
  check[r,u]+=np.array(contributions(st[1],np.arange(len(d)),d,ok))
summary=[]
for q in rows('inventory.csv'):
 r,u=q['region'],q['route'];a,b=check[r,u]
 R=float(q['ref_large_pct']);z=float(q['assigned_large_pct'])
 assert abs(100*a/b-z)<1e-9
 h=100*20*(float(q['large_L'])+float(q['large_S']))/b
 lo,hi=[ratio_bound(sets[r,u],i)for i in [-1,1]]
 assert lo-1e-8<=z<=hi+1e-8
 summary.append(dict(region=r,route=u,reference=R,hits=int(b),pred_large=int(a),composition=h-R,crossing=z-h,gap=z-R,pooled_pct=z,low=lo,high=hi))
with (D/'composition.csv').open('w',newline='',encoding='utf8')as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
count=0
with tempfile.TemporaryDirectory()as tmp:
 t=Path(tmp)
 for n in ['ref.json','solve.py']:shutil.copyfile(D/n,t/n)
 for chosen,policy in enumerate(['base','center','diameter','both']):
  g=rd('graph25.json')
  # always use the original broad eligibility group to keep the same 10/18 sites
  for key,item in g['items'].items():
   for k,entry in enumerate(item['views']):independently_match(entry,flags[key][k],chosen)
  (t/'graph25.json').write_text(json.dumps(g),encoding='utf8')
  subprocess.run([sys.executable,'-I','-B','solve.py','25'],cwd=t,check=True)
  with np.load(t/'blocks25.npz') as xx:
   for row in rows('bounds.csv'):
    if row['condition']!=policy:continue
    region,group,pair=(row[q] for q in ('region','group','pair'))
    i=list(xx['names']).index('can' if group=='eligible25'else group)
    v=xx[region+'/metrics/'+pair][:,:,i].sum((0,1))/20
    for j,o in enumerate('GRCB'):
     for h,key in enumerate(['base','min','max']):
      assert abs(v[j,h]-float(row[o+'_'+key]))<1e-8,(row,o,key,v)
      count+=1
assert count==1392
print(json.dumps(dict(cells=count,compositions=len(summary),lists=240,conditions=4)))