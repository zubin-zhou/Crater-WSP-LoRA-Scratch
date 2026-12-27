"""Reproduce the survey-level caps from the coordinates in Appendix H.
Run from the unpacked bundle. No raw images or training environment required.
"""
from pathlib import Path
from math import radians, sin, pi, isclose
import json, csv
import numpy as np
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Enable Python assertions")
def both(values,lo,hi):
    return sorted(z for j in values for z in [lo-j,hi+j])
mars=both(range(3,40,6),0,1)
# north edges (degrees), windows per row, and the cap triplets in the evaluation records
surveys=[
 ('Moon',1737.4,128,both(range(3,46,6),0,1),43,[304,608,1216]),
 ('Mars west',3396,128,mars,28,[178,357,714]),
 ('Mercury',2439.4,64,both(range(3,48,4),1,1),28,[296,591,1183]),
 ('Ceres',470,60,both(range(3,49,5),64/60,64/60),24,[210,420,839]),
 ('Mars east',3396,128,mars,20,[127,255,510])]
tex=(root/'source/main.tex').read_text(encoding='utf-8')
detail=(root/'source/protocol.tex').read_text(encoding='utf-8')
assert all(x in tex for x in [r'K_r=\max(1,\mathrm{round}(rS/a))',r'3,513~km$^2$',r'$K=K_1$'])
assert all(x in detail for x in [r's=\pi R/(180p)',r'a=(128s)^2','178, 357, 714','127, 255, 510'])
with (root/'more/areas.csv').open(encoding='utf-8-sig',newline='') as stream:
 areas={t['region']:float(t['total_km2']) for t in csv.DictReader(stream) if float(t['diameter'])==0}
result={}
for name,radius,ppd,edges,width,recorded in surveys:
 theta=128/ppd
 S=sum(radians(width*theta)*radius**2*(sin(radians(y))-sin(radians(y-theta))) for y in edges)
 a=(128*pi*radius/(180*ppd))**2
 caps=[max(1,round(f*S/a)) for f in (0.5,1,2)]
 assert caps==recorded,(name,caps,recorded)
 if name!='Mars east':
  line=next(t for t in tex.splitlines() if t.startswith(name.split()[0]+' & '))
  assert int(line.split('&')[-1].strip().rstrip(chr(92)))==caps[1]
 if name.startswith('Mars'):
  assert isclose(S,areas[name.split()[-1]],abs_tol=1e-6)
 result[name]=dict(area_km2=S,equatorial_tile_km2=a,caps=caps,windows=len(edges)*width)
assert sum(d['windows']for k,d in result.items()if k!='Mars east')==2232
n=0
unfilled=[]
with np.load(root/'paired/P0/bands.npz',allow_pickle=False) as data:
 caps=np.array([result['Mars west']['caps'],result['Mars east']['caps']])[:,None,None,None,:]
 for key in data.files:
  if key in ('west','east'):continue
  counts=data[key][...,14]
  n+=counts.size
  assert (counts<=caps).all() and (counts[...,1]==caps[...,1]).all()
  for idx in np.argwhere(counts<caps):
   i,j,k,d,t=map(int,idx)
   unfilled.append([key,i,j,k,d,t,int(counts[i,j,k,d,t]),int(caps[i,0,0,0,t])])
assert n==1920 and sorted(unfilled)==[['d3.96.A',0,3,0,1,2,596,714],['d3.96.A',1,3,0,1,2,476,510]]
report=dict(surveys=result,vit_lists=n,below_cap=unfilled)
(root/'caps.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
print('Verified 15 cap values, 1,920 list lengths and two shorter lists at twice the standard budget.')
