"""Reconstruct design indices and compare to the exported coordinate lists."""
from pathlib import Path
import hashlib,csv,math,itertools
from collections import defaultdict
base=Path(__file__).resolve().parent
def hx(*x):return hashlib.sha256('|'.join(map(str,x)).encode()).hexdigest()
def rows(f):
 with (base/f).open(encoding='utf8',newline='') as fp:return list(csv.DictReader(fp))
samples=rows('splits.csv')
footprints=rows('footprints.csv')
assert len(samples)==3840 and len(footprints)==180
for t,total in [('lunar',688),('mola',392),('mercury',672),('ceres',480)]:
 data=[r for r in samples if t==r['body']]
 pool={}; sets={}
 for d in range(5):
  pack=t+str(d)
  drawn=sorted(range(total),key=lambda j:hx('a61',2026122161,'support',t,d,j))[:192]
  first=sorted(range(32,192),key=lambda j:hx('experiment94','subset',61,pack,j))[:32]
  perm=first+sorted(set(range(192))-set(first),key=lambda j:hx('experiment94','rest',61,pack,j))
  for j,k in enumerate(perm):
   row=data[192*d+j]
   assert [int(row[r])for r in ['draw','permuted_position','pack_position','support_pool_index']]==[d,j,k,drawn[k]]
   yx=tuple(float(row[c]) for c in ['north_deg','left_east_deg','tile_width_deg'])
   assert pool.setdefault(drawn[k],yx)==yx
  for b in (0,1):
   s=defaultdict(set)
   for row in data[192*d:192*(d+1)]:s[row['split'+str(b)]].add(int(row['support_pool_index']))
   assert [len(s[f])for f in ['train12+96','train96','cal','other']]==[12,84,8,88]
   sets[b,d,12]=s['train12+96'];sets[b,d,96]=s['train12+96']|s['train96'];sets[b,d,8]=s['cal']
  for n in (8,12,96):assert len(sets[0,d,n]&sets[1,d,n])==(32 if n==96 else 0)
 bands=[r for r in footprints if r['body']==t]
 for r in bands:
  a=float(r['north_deg']);b=float(r['left_east_deg']);w=float(r['tile_width_deg'])
  for y,x,u in pool.values():
   assert abs(w-u)<1e-8
   if abs(y-a)<w-1e-7:
    for j in range(int(r['tiles'])):assert abs((x-b-w*j+180)%360-180)>=w-1e-7
 print(t,len(pool),'distinct support tiles sampled. No nominal footprint overlaps.')
