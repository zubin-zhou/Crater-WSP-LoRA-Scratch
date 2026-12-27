"""Cross-check the early 12-tile schedules, published primary comparisons and same-list counts."""
from pathlib import Path
import hashlib, numpy as np, csv,json,itertools
D=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rows(f):return list(csv.DictReader((D/f).read_text(encoding='utf-8-sig').splitlines()))
def write(f,t):
 with (D/f).open('w',encoding='utf-8-sig',newline='')as o:
  w=csv.DictWriter(o,fieldnames=list(t[0]),lineterminator='\n');w.writeheader();w.writerows(t)
def one(rr,**kw):
 a=[q for q in rr if all(q[k]==v for k,v in kw.items())]
 assert len(a)==1
 return a[0]
def eq(x,y):assert np.allclose(x,y,atol=1.e-7,rtol=0),(x,y)
assert __debug__
for k,h in json.loads((D/'evidence_inputs.json').read_bytes()).items():assert sha(D/k)==h
d=np.load(D/'bands217.npz',allow_pickle=False)
assert len(d.files)==842
gen=np.random.default_rng(217);a=gen.multinomial(5,[.2]*5,10000);b=gen.multinomial(14,[1/14]*14,10000)
weights=np.vstack([np.ones((1,70)),(a[:,:,None]*b[:,None,:]).reshape(-1,70)])
den={r:weights@np.tile(d['den_'+r],5)for r in ('west','east')}
schedules=['12_32','12_256','96_256'];primary={};vals={};bk={}
v39={q['key']:q for q in rows('v39.csv')}
def val(s):return float(v39[s]['v1'])
old=rows('levels217.csv')
for model in ['d3','momo']:
 s={}
 for config,arm in itertools.product(schedules,['A','V','W','K','A0','H0','H']):
  row=one(old,model=model,budget=config,arm=arm)
  sides=[]
  for reg in ('west','east'):
   arr=np.array([[d[f'{model}_{z}_{k}_{config}_{arm}_{reg}']for k in range(2)]for z in range(5)])
   num=arr.mean((1,2)).ravel()
   series=(weights@num)/den[reg]*100
   eq(series[0],float(row[reg]));sides.append(series)
   if config=='96_256'and model=='d3':bk[reg,arm]=arr.reshape(5,2,2,3,14)[:,:,:,1,:].sum()/20
  s[config,arm]=(sides[0]+sides[1])/2
  eq(s[config,arm][0],float(row['rec']))
 for i,j in [('A','W'),('A','K'),('V','W'),('V','K'),('A','V')]:primary[model,i+'-'+j+'_96']=s['96_256',i]-s['96_256',j]
 primary[model,'schedule']=s['12_32','A']-s['12_256','A']
 primary[model,'interaction']=primary[model,'schedule']-(s['12_32','H']-s['12_256','H'])
mat=np.stack(list(primary.values()),1);sd=mat[1:].std(0);crit=np.quantile(np.max(np.abs(mat[1:]-mat[0])/sd,1),.95)
for i,(model,e)in enumerate(primary):
 row=one(rows('primary217.csv'),model=model,contrast=e);est=mat[0,i]
 eq([est,est-crit*sd[i],est+crit*sd[i]],[float(row[k])for k in ['pp','lo','hi']])
print('217: 420 archives, 42 route settings and 14 simultaneous intervals verified',crit)
for product in ['H','P']:
 for route in 'WTICD':
  for cmp in 'AV':
   for budget in ('12','96'):
    key='primary/'+product+'/'+route+cmp+'/'+budget
    prefix='multi/'+product+'/'+budget+'/'
    eq(val(prefix+route)-val(prefix+cmp),val(key))
    if budget=='96':assert float(v39[key]['v3'])<0
   eq(val('primary/'+product+'/'+route+cmp+'/change'),val('primary/'+product+'/'+route+cmp+'/96')-val('primary/'+product+'/'+route+cmp+'/12'))
for t in ['mola','lunar']:
 for m in ['CNN','d3','momo']:
  u='gaps/'+t+'/'+m+'/'
  eq(val(u+'A-V'),val(u+'A-H')+val(u+'H-M')-val(u+'V-M'))
for reg in ['east','west']:
 for cmp in ['A-M','A-V','M-V']:
  for group,k in [('full','all'),('upper','large')]:
   x=one(rows('intervals70.csv'),region=reg,pair=cmp,group=group,mode='grid',metric='correct_pp')
   eq(float(x['estimate']),(-1 if cmp=='M-V' else 1)*val(f'correct/{reg}/d3/{k}/'+('V-M'if cmp=='M-V'else cmp)))
print('193-194 60 primary estimates, 223 paths, 227 endpoints matched')
basegraph=json.loads((D/'graph25.json').read_bytes())['items']
refined=json.loads((D/'graphs.json').read_bytes())['items']
out=[]
for reg in ('west','east'):
 for arm in ['M','A','V','H','P','A0']:
  mn='M'if arm=='M'else arm
  geo='Mars_W' if reg=='west'else 'Mars_E'
  for mode in ['grid','native','wide']:
   def get(group):
    return one(rows('levels.csv'),region=reg,mode=mode,group=group,arm=arm,det='both')
   def qty(group,key):return float(get(group)[key])
   allhit=qty('full','hit')
   keys=[f'd3.{i}.{j}.{arm}.{reg}'for i,j in itertools.product(range(5),range(2))]
   if mode=='grid':
    hits=sum(len(o['chosen']) for k in keys for o in basegraph[k]['views'])/20
    if arm!='P':eq(hits,bk[reg,'W'if arm=='M'else arm])
   else:
    hits=sum(len(o[1 if mode=='native'else 2]['chosen'])for k in keys for o in refined[k])/20
   three=float(one(rows('init39.csv'),model='d3',region=geo)['W'if arm=='M'else arm]) if mode=='grid'else ''
   out.append(dict(region=reg,mode=mode,route=arm,K=357 if reg=='west'else 255,
     all_centers_threecap=three,all_centers_hit_pct=100*hits/d['den_'+reg].sum(),
     complete_hit_pct=100*allhit/qty('full','n'),full_correct_pct=qty('full','pct'),upper_correct_pct=qty('upper','pct'),upper_correct_n=qty('upper','correct')))
for reg in ('west','east'):
 for mode in ('grid','native','wide'):
  rr=[q for q in out if q['mode']==mode and q['region']==reg]
  for label in ['full_correct_pct','upper_correct_pct','upper_correct_n']:
   st={q['route']:q[label]for q in rr}
   eq(st['A']-st['V'],(st['A']-st['H'])+(st['H']-st['M'])+(st['M']-st['V']))
write('chain.csv',out)
