"""Replay v44 paired analyses from pooled counts per draw and latitude band."""
from pathlib import Path
import json,re,csv,hashlib,math
import numpy as np
from scipy.integrate import quad
D=Path(__file__).resolve().parent
root=D.parent
def rd(n):return json.loads((D/n).read_bytes())
for key,digest in rd('inputs.json').items():
 assert hashlib.sha256((D/key).read_bytes()).hexdigest()==digest
a=rd('bands.json');o=rd('observed.json');expected=rd('expected.json')
tex=(root/'source/protocol.tex').read_text(encoding='utf8')
body=(root/'source/main.tex').read_text(encoding='utf8')
def cells(tag):
 t=tex.split('label{tab:'+tag+'44}')[1].split('\\midrule',1)[1].split('\\bottomrule')[0]
 return [[f.replace('$','').replace('\\,','').strip() for f in x.strip().removesuffix('\\\\').split('&')]for x in t.splitlines()if '&' in x]
def s(x):return f'{x:.2f}'
def pos(x):return f'{x:+.2f}'
def rng(x):return '['+','.join(map(s,x))+']'
def ci(x,sign=False):return (pos if sign else s)(x[0])+rng(x[1:])
rows=cells('cal');assert len(rows)==6
for row,(n,mode) in zip(rows,[(n,m)for n in (12,96)for m in ('original','pixel','tile')]):
 vals={v['arm']:v['mean']for v in o['calibration'] if v['n']==n and v['cond']==mode}
 assert row[2:]==[s(vals[r])for r in 'WAVP']+[s(vals['A']-vals['W'])]
for n in (12,96):
 x=[v for k,v in o['overlap'].items()if k.endswith('_'+str(n))]
 assert sum(v['positive']for v in x)==51392
 assert sum(v['pixels']for v in x)==(730 if n==12 else 9231)
 assert sum(bool(v['tile'])for v in x)==(1 if n==12 else 9)
 assert sum(v['shared']for v in x)==(1 if n==12 else 27)
rows=cells('replay');assert len(rows)==5
for row,r in zip(rows,'WAVPV'):
 pair=[z for z in o['repeats']if z['key'].endswith('_'+r) and z['key'].split('_')[3]==row[1]]
 assert [z['reg'] for z in pair]==['west','new']
 cols=[' / '.join(f'{z[k]:.3f}' for z in pair) for k in ['iou','jac']]
 changes=[z['now']['correct']-z['base']['correct'] for z in pair]
 assert row[3:]==cols+[' / '.join(pos(t)if t else '0.00'for t in changes)]
 if r=='P' or row[1]=='12':
  assert all(f"{pair[0][key]:.3f}" in tex for key in ['cut','flash','current'])
# Counts sum both splits and both detectors. Negative entries in changes are paired differences.
def bands(k,field):return np.array(a['totals'][k][field],dtype=float)/4
def weights(seed):
 rng=np.random.default_rng(seed)
 draw=np.vstack((np.ones(5),rng.multinomial(5,[.2]*5,20000)))/5
 block=np.vstack((np.ones(14),rng.multinomial(14,[1/14]*14,20000)))
 return lambda mat:np.sum((draw@mat)*block,axis=1),block
def interval(records,name):
 vals=np.array(list(records.values()));v=vals[:,0];se=vals[:,1:].std(1,ddof=1)
 c=np.quantile(np.max(abs(vals[:,1:]-v[:,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
 out={k:[p,p-c*t,p+c*t]for k,p,t in zip(records,v,se)}
 assert set(out)==set(expected[name])
 for k,row in out.items():np.testing.assert_allclose(row,expected[name][k],rtol=0,atol=1.e-8)
 return out
geo=rd('../more/geometry.json');refs=rd('../more/ref.json')
def eligible(y,width):
 R=3396;h=20/R
 return R**2/1e6*quad(lambda x: math.cos(x)*(math.radians(width)-2*math.asin(math.sin(h)/math.cos(x))),math.radians(y-1)+h,math.radians(y)-h)[0]
area={};size={};whole={}
for reg in ('west','east'):
 rec=refs[reg];d=np.array(rec['diameter']);ix=np.array(rec['band'],dtype=int)
 mask=(d>=10)&(d<40)&(np.array(geo[reg]['max_diameter'])>=40)
 def count(keep):return np.bincount(ix[keep],minlength=14)
 size[reg]=[count(mask&(d<20)),count(mask&(d>=20))]
 whole[reg]=count(np.array(rec['complete'],dtype=bool))
 area[reg]=np.array([eligible(*b)for b in geo[reg]['bands']])
 assert int(whole[reg].sum())==(169 if reg=='west'else 106)
 for r in 'WAVP':
  k=reg+'.'+r+'.base'
  np.testing.assert_array_equal(sum(bands(k,x)for x in ['small','large','missS','missL']),np.tile(sum(size[reg]),(5,1)))
pool,bw=weights(261);pc={};den={};gain={}
for reg in ['west','east']:
 for mod in ['original','pixel','tile']:
  for r in 'WV':
   label=reg+'.'+mod+'.'+r
   if mod=='original':
    def mat(field):return bands(reg+'.A.base',field)-bands(reg+'.'+r+'.base',field)
    v=np.stack([mat(field)for field in ['same','right','ret']],axis=1)
   else:v=np.array(a['changes'][label])/4
   pc[label]=100*pool(v[:,0])/(bw@whole[reg]);den[label]=pool(v[:,1])/(bw@area[reg])
   if reg=='east'and r=='W':
    gain[mod]=pool(v[:,2])
    if mod!='original':gain['shift_'+mod]=gain[mod]-gain['original']
pp=interval(pc,'pp');density=interval(den,'density');large=interval(gain,'large')
rows=cells('calgaps');assert len(rows)==3
for i,mod in enumerate(['original','pixel','tile']):
 assert rows[i][1:]==[ci(pp[reg+'.'+mod+'.'+r])for r in 'WV' for reg in ['west','east']]
 assert abs(large[mod][0]-sum(o['cal_effects'][i]))<1e-8
assert rng(large['shift_tile'][1:]) in tex
for reg in ['west','east']:
 for r in 'WV':
  assert s(density[reg+'.original.'+r][0]) in tex
  assert rng(density[reg+'.tile.'+r][1:]) in tex
pool,bw=weights(260)
cap={(t['region'],t['arm'].replace('M','W')):t for t in csv.DictReader((root/'area/density.csv').read_text().splitlines())if t['tol']=='25'}
residual={};values=[];corr={}
for j,(field,miss) in enumerate([('small','missS'),('large','missL')]):
 ar={reg:bw@area[reg] for reg in area}
 cat=(bw@size['east'][j])/ar['east']-(bw@size['west'][j])/ar['west']
 assert s(cat[0]) in tex
 if j:assert rng(np.quantile(cat[1:],[.025,.975])) in tex
 for r in 'WAVP':
  def diff(k):return pool(bands('east.'+r+'.base',k))/ar['east']-pool(bands('west.'+r+'.base',k))/ar['west']
  delta=diff(field);error=delta-cat;loss=-diff(miss)
  residual[r+field]=error
  def bound(reg,b):return float(cap[reg,r][field+'_'+b])/ar[reg][0]
  x=[bound('east','min')-bound('west','max'),bound('east','max')-bound('west','min')]
  values.append([pos(delta[0]),rng(x),pos(loss[0]),pos(error[0]-loss[0])])
  if j:
   assert x[0]>0 and abs(loss[0])>abs(error[0]-loss[0])
   if r=='A':
    assert all(s(v)in body for v in [delta[0],error[0],loss[0],cat[0]])
    assert all(s(bands(reg+'.A.base','missL').sum()/5) in tex for reg in area)
out=interval(residual,'regional');rows=cells('regional');assert len(rows)==8
for row,val,stat in zip(rows,values,out.values()):
 assert row[2:]==val+[ci(stat,True)],(row,val,stat)
for r in 'WAVP':
 def gap(k):return pool(bands('east.'+r+'.rematch',k)-bands('east.'+r+'.base',k))
 corr[r+'pp']=gap('same')*100/(bw@whole['east']);corr[r+'ret']=gap('ret')
effect=interval(corr,'adjusted');rows=cells('correct');assert len(rows)==4
for row,r in zip(rows,'WAVP'):
 def total(k):return s(bands('east.'+r+'.'+k,'same').sum()/5)
 assert row[1:]==[total('base'),s(o['aggregation']['east.'+r+'.fixed']),total('rematch'),ci(effect[r+'pp'],True),ci(effect[r+'ret'],True)]
print('Tables 33 to 37 checked. Recomputed 45 simultaneous intervals in five families, 20,000 paired resamples each.')
