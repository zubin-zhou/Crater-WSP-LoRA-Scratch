"""Independent consistency checks for primary claims. Requires normal python, not -O."""
import csv,json,hashlib,math,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(name):return list(csv.DictReader((D/name).read_text(encoding='utf-8-sig').splitlines()))
def read(name):return json.loads((D/name).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def same(x,y):assert abs(float(x)-float(y))<1.e-6,(x,y)
def spans(r):return float(r['lo'])<=0<=float(r['hi'])
assert __debug__
a=read('remote-check.json');b=read('stats.json')
assert a['eval']==read('remote.json')and a['fit']['plan']==a['validation']['plan']==sha('plan.md')
assert a['eval']['locked']==a['inputs']['locked.json']==read('graphs.json')['locked']
assert a['eval']['code']==a['eval']['fit']['code']==0 and b['valid']==10000 and b['active']==70
val=a['validation'];assert val['all']['maxdiff']<3.e-13
q=rows('quality.csv');flat=[]
for i,m in enumerate(['native','wide']):
 for k in ['all','three']:
  cur=[r for r in q if r['mode']==m and r['det']=='both'and (k=='all'or r['arm']in ['M','A','V'])]
  qty={f:sum(int(r[f])for r in cur)for f in 'n changed up down empty clamp overlap full_old full_fixed full_updated upper_old upper_fixed upper_updated'.split()}
  assert qty['n']==val[k]['n'] and qty['up']+qty['down']==val[k]['cross'][i]
  if i==0 and k=='three':
   assert all(r['full_old']==r['full_fixed']and r['upper_old']==r['upper_fixed']for r in cur)
  flat.append(dict(mode=m,scope=k,**qty))
with (D/'movement.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.DictWriter(f,list(flat[0]),lineterminator='\n');w.writeheader();w.writerows(flat)
e=rows('effects.csv')
assert len(e)==252
z={(r['region'],r['mode'],r['group'],r['arm'],r['det']):r for r in rows('levels.csv')}
for r in e:
 a1,a0=r['pair'].split('-')
 def g(arm):return float(z[r['region'],r['mode'],r['group'],arm,r['det']]['correct'])
 same(g(a1)-g(a0),r['G_base'])
 for letter in 'GRCB':assert float(r[letter+'_min'])<=float(r[letter+'_base'])<=float(r[letter+'_max'])
 same(float(r['R_base'])+float(r['C_base']),r['G_base']);same(float(r['R_base'])-float(r['C_base']),r['B_base'])
 if r['group']=='full'and r['pair']in ['A-M','A-V','M-V']:assert float(r['G_min'])>0
 if r['det']=='both'and r['group']=='upper'and r['pair']=='A-M':assert float(r['B_min'])>0
by={(r['region'],r['group'],r['mode'],r['pair']):r for r in e if r['det']=='both'}
c=rows('intervals70.csv');assert len(c)==70
for r in c:
 def pt(mode):
  t=by[r['region'],r['group'],mode,r['pair']]
  return float(t['G_base'])*100/float(t['n']) if r['metric']=='correct_pp' else float(t['B_base'])
 m=r['mode'].split('-')
 same(pt(m[0])-(pt('grid')if len(m)==2 else 0),r['estimate'])
 if len(m)==2 or r['metric']=='R_minus_C' or r['pair']=='M-V':assert spans(r)
 elif r['group']=='full' or r['pair']=='A-M':assert float(r['lo'])>0
for r in rows('shares.csv'):
 same(abs(float(r['A'])-float(r['catalog']))-abs(float(r['V'])-float(r['catalog'])),r['gap'])
 assert float(r['low'])<=float(r['gap'])<=float(r['high'])
 if r['region']=='east' and r['sites']=='common40':
  if r['rule']in ['vote','ring']:assert float(r['high'])<0
  else:assert (float(r['low'])>0)==(r['mode']=='grid'or(r['mode']=='native' and r['rule']=='hits'))
 if r['region']=='east' and r['sites']=='full'and r['rule']=='hits':assert float(r['low'])<0<float(r['high'])
v={r['key']:r for r in rows('v39.csv')}
for r in rows('init39.csv'):
 same(float(r['P'])-float(r['V']),r['P_V']);same(float(r['P'])-float(r['A']),r['P_A'])
 if r['region']=='Mars_E':continue  # same models, transfer strip outside four primary controls
 u=v['init/'+r['region']+'/'+r['model']+'/P-V']
 same(float(r['P'])-float(r['V']),u['v1']);assert float(u['v2'])>0
 assert float(r['P'])>float(r['A'])
t=next(r for r in rows('omit193.csv')if r['product']=='P'and r['pair']=='DV'and r['term']=='mercury12')
assert spans(t)and float(v['primary/P/DV/12']['v2'])>0
for reg in ['east','west']:
 for tag in ['momo/all/A-M','d3/all/V-M']:
  u=v['correct/'+reg+'/'+tag];assert float(u['v2'])<0<float(u['v3'])
print('Verified: 252 contrasts, 70 simultaneous intervals, candidate movement, shares and route controls.')
