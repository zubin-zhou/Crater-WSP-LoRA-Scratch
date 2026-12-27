# Run with python -B verify42.py after the two statistical replays.
from pathlib import Path
from collections import defaultdict
import hashlib, csv, json, re, sys, os
G=Path(__file__).resolve().parent
def read(f):return Path(f).read_text(encoding='utf-8-sig')
def rows(f):return list(csv.DictReader(read(f).splitlines()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(f,c):f.write_bytes((json.dumps(c,ensure_ascii=False,indent=2)+'\n').encode())
assert __debug__
for key,h in json.loads((G/'expected42.json').read_bytes()).items():assert sha(G/key)==h,key
V=read(G/'source/main.tex').splitlines()
Q=read(G/'source/protocol.tex').splitlines()
import numpy as np
a=np.load(G/'replay/inputs.npz',allow_pickle=False)
r0={k['key']:float(k['v1']) for k in rows(G/'replay/recomputed.csv')if k['key'].startswith('multi/')}
arms="WTICDGAVB"
records=[]; report=[]
for count in (12,96):
 for mode in 'HP':
  rr=[]
  for t in ('lunar','mola','mercury','ceres'):
   den=int(120*a['group/'+t].sum())
   r={arm:100*float(a[f'multi/{mode}/{count}/{t}/{arm}'].sum())/den for arm in arms}
   best=max('WTICD',key=r.get)
   records.append([count,mode,t,den]+[f'{r[k]:.8f}'for k in arms]+[best])
   rr.append(r)
   report.append([count,mode,t,best]+[f'{r[k]:.2f}'for k in [best,'B','G','A','V']])
  for arm in arms:
   m=np.mean([r[arm]for r in rr])
   assert abs(m-r0[f'multi/{mode}/{count}/{arm}'])<1e-8
assert len(records)==16

with (G/'by-body.csv').open('w',newline='',encoding='utf-8-sig')as qst:
 z=csv.writer(qst)
 z.writerow(['fit_tiles','modality_H_elevation_P_gray','body_mola_is_Mars','catalog_centers_x120']+[k+'_recall_pct'for k in arms]+['top_WSP_key'])
 z.writerows(records)
js(G/'grid.json',report)
from collections import defaultdict
def samples(lines):
 b=re.findall(r'\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}','\n'.join(lines),re.S)
 assert len(b)==37
 b=b[:30] # Later tables have dedicated checks.
 out={}
 # Upstream numerical archives use the pre-insertion index.
 for page_id,tbl in enumerate(b,1):
  i=0 if page_id==12 else page_id if page_id<12 else page_id-1
  if i==2:continue
  body=tbl.split(r'\midrule',1)[1]
  start=2 if i==0 else [3,0,2,2,2,1,2,4,2,1,2,1,1,3,1,2,3,3,2,3,2,2,1,1,2,2,2,1,2][i-1]
  data=[]
  for row in body.splitlines():
   if '&'not in row:continue
   r=' '.join(row.split('&')[start:])
   r=re.sub(r'\\multicolumn\{\d+\}\{[clr]\}', '',r).replace(r'\,','').replace('$','').replace('---','').replace(' ', ' ')
   if i in (1,8):r=r.replace(',','')
   data.extend(re.findall(r'-?\d+(?:\.\d+)?',r))
  out[i]=data
 return out
new=samples(V+Q)
verified=defaultdict(list)
for name in ['table-values.csv','new-tables.csv','verified36.csv','verified37.csv']:
 for r in rows(G/'replay'/name):
  k=int(r['table'])if 'table'in r else dict(FLOW=18,BOUNDS=19,UPPER=20)[r['panel']]
  verified[k].append(r.get('printed',r.get('verified')))
for z in rows(G/'more/ordering.csv'):
 for f in ('share_A','share_V','gap','gap_min','gap_max'):verified[28].append(f"{float(z[f]):.2f}")
for z in rows(G/'review245/fractions.csv'):
 if (z['strip'],z['tol'],z['sample'])==('east','25','common40'):
  for f in ('LoRA','scratch','gap','lower','upper'):verified[28].append(f"{float(z[f]):.2f}")
assert len(verified[28])==35
sc=next(z for z in rows(G/'review245/retention.csv')if (z['strip'],z['tol'],z['sample'])==('east','25','common40'))
assert [float(sc[k])for k in ('complete','upper_n','M','A','V','delta','min_AM','max_AM')]==[52,17,5.2,8.5,4.65,3.3,2.6,3.7]
assert all(z in '\n'.join(V) for z in ('17 are large','3.30 more','32.69','33.80','35.40','82.36','65.03','31.31','3.55 to 4.95','-1.52,10.32'))
assert all(z in '\n'.join(Q)for z in ('8.50','5.20','4.65','2.60 to 3.70'))
def unique(rr,**vals):
 r=[q for q in rr if all(q[k]==v for k,v in vals.items())]
 assert len(r)==1,vals
 return r[0]
def fmt(v):return f'{float(v):.2f}'
def pack(r,keys):return [fmt(r[k])for k in keys]
def confirm(t,terms):
 for v in terms:assert v in t,v
ref=G/'refit'
refs=rows(ref/'intervals70.csv')
assert len(refs)==70
assert len(new[29])==54
for region in ['west','east']:
 for pair in ['A-M','A-V','M-V']:
  for mode in ['grid','native','wide']:
   z=unique(refs,region=region,pair=pair,mode=mode,group='full',metric='correct_pp')
   verified[29].extend(pack(z,['estimate','lo','hi']))
def cluster(r):return '['+','.join(pack(r,['lo','hi']))+']'
base='\n'.join(V);notes='\n'.join(Q)
endpoints=rows(G/'replay/recomputed.csv')
for reg in ['west','east']:
 for pair in ['A-M','A-V']:
  z=unique(endpoints,key=f'correct/{reg}/d3/all/{pair}')
  pval,low,high=pack(z,['v1','v2','v3'])
  confirm(base,[pval]);confirm(notes,[pval,'['+low+','+high+']'])
for name in ['d3','CNN']:
 z=unique(endpoints,key=f'correct/west/{name}/all/V-M')
 pt,low,high=pack(z,['v1','v2','v3'])
 confirm(notes,[pt,'['+low+','+high+']'])
for mode in ['grid','native','wide']:
 z=unique(refs,region='east',mode=mode,metric='R_minus_C')
 confirm(notes,[cluster(z)])
 z=unique(rows(ref/'effects.csv'),region='east',mode=mode,group='upper',pair='A-M',det='both')
 confirm(notes+base,pack(z,['R_base','C_base']))
 for rule in ['hits','equal_detectors']:
  z=unique(rows(ref/'shares.csv'),region='east',sites='common40',mode=mode,rule=rule)
  confirm(notes,pack(z,['low','high']))
z=unique(refs,region='east',mode='native',metric='correct_pp',pair='A-V',group='upper')
confirm(notes,[fmt(z['estimate']),cluster(z)])
z=unique(rows(ref/'effects.csv'),region='east',mode='wide',group='upper',pair='A-M',det='vote')
confirm(notes,pack(z,['G_min','G_max']))
for mode in ['native','wide']:
 z=unique(rows(ref/'movement.csv'),mode=mode,scope='three')
 keys=['n','empty','clamp']+(['changed','upper_fixed','upper_updated']if mode=='native'else ['up','down'])
 confirm(notes.replace('{,}',','),[format(int(z[k]),',')for k in keys])
for model in ['d3','momo']:
 vals=[fmt(unique(rows(ref/'levels217.csv'),model=model,budget='12_256',arm=arm)['rec'])for arm in ['W','A','V']]
 assert vals==new[0][(0 if model=='d3'else 26):][:3]
for contrast in ['schedule','interaction']:
 z=unique(rows(ref/'primary217.csv'),model='d3',contrast=contrast)
 confirm(notes,[fmt(-float(z['pp'])),'['+','.join(fmt(-float(z[k]))for k in ['hi','lo'])+']'])
k=G/'controls'
t=rows(k/'levels220.csv');e=rows(k/'primary220.csv')
for z in t:assert abs((float(z['first'])+float(z['second']))/2-float(z['rec']))<1e-8
for model in ['d3','momo']:
 def get(arm):return float(unique(t,model=model,arm=arm)['rec'])
 z=unique(e,model=model,contrast='L-V')
 assert abs(get('L')-get('V')-float(z['pp']))<1e-8
 confirm(base,[fmt(z['pp']),cluster(z)])
 confirm(notes,[fmt(get('F')),fmt(get('B'))])
norm=json.loads((k/'receipt219.json').read_bytes())
assert sha(k/'primary219.csv')==norm['primary']
r=norm['levels']['d3']
z=unique(rows(k/'primary219.csv'),model='d3',contrast='Whigh-W')
assert abs(r['Whigh']-r['W']-float(z['pp']))<1e-8
assert abs(r['W']-float(unique(t,model='d3',arm='W')['rec']))<1e-8
confirm(base,[fmt(z['pp']),cluster(z),fmt(r['Whigh']-r['K']),fmt(r['K']-r['W'])])
confirm(notes,[fmt(h) for h in r.values()])
print('Checked Table 30, matched-donor controls, training schedules, diameter assignment, and pooling.')

# Extra budget and diameter controls. Attribute every table to its current number.
b0=G/'paired/P0';b1=G/'paired/P1'
newtable=[]
def at(f,**kwargs):return unique(rows(f),**kwargs)
def interval(z):return [fmt(z[k])for k in ('est','lo','hi')]
for mo in ('d3','momo'):
 for size in ('12','96'):
  rec=[fmt(at(b0/'recall.csv',model=mo,tiles=size,arm=a)['recall'])for a in 'MAVP']
  for j,arm in enumerate('WAV'):
   assert rec[j]==fmt(at(ref/'levels217.csv',model=mo,budget=size+'_256',arm=arm)['rec'])
  newtable.extend(rec)
  for term in ['A-M','P-V','P-A']:
   z=at(b0/('routes_ci.csv'if term=='A-M'else 'control_ci.csv'),model=mo,tiles=size,gap=term)
   newtable.extend(interval(z))
   if mo=='d3'and term=='A-M' or term.startswith('P-')and size=='12':confirm(base,[fmt(z['est'])])
  assert all(float(at(b0/'routes_ci.csv',model=mo,tiles=size,gap=g)['lo'])>0 for g in ['A-V','M-V'])
  assert all(float(at(b0/'control_ci.csv',model=mo,tiles=size,gap=g)['lo'])>0 for g in ['P-M','P-A','P-V'])
 for pair in ['A-M','P-V']:
  z=at(b0/('routes_ci.csv'if pair=='A-M'else 'control_ci.csv'),model=mo,tiles='96minus12',gap=pair)
  confirm(notes,[fmt(z['est']),cluster(z)])
  if pair=='A-M' and mo=='d3':confirm(base,[fmt(z['est']),cluster(z)])
assert len(newtable)==52
verified[0]=newtable
assert 'We did not fit' not in notes
refctrl=at(b1/'matched_controls.csv',region='west',width='0',arm='common')
confirm(base,[refctrl['n'],fmt(-float(refctrl['ring'])),fmt(-float(refctrl['vote']))])
confirm(notes,[refctrl['n'],fmt(-float(refctrl['difference']))])
for det in ['0','1']:
 o=at(b1/'geometry_controls.csv',region='west',width='0',detector=det)
 confirm(notes,[o['hits'],o['sites']])
v=[-float(x['difference'])for x in rows(b1/'matched_controls.csv')if x['width']!='0'and x['arm']=='common']
assert len(v)==6 and min(v)>0
confirm(notes,[fmt(min(v)),fmt(max(v))])
for tag in ['grid','nearest']:
 u=[float(x['bias'])for x in rows(b1/'bias_levels.csv')if x['condition']==tag and x['arm']in ('M','A','V') and x['det']=='both']
 assert len(u)==6
 confirm(notes,[fmt(min(u)),fmt(max(u))])
for reg in ['west','east']:
 entry=at(b1/'bias_ci.csv',region=reg,endpoint='shared',arm='A-M')
 confirm(notes,[fmt(entry['est']),cluster(entry)])
 for val in ['grid','native','wide']:
  for det in ['ring','vote']:
   for pair in ['A-M','A-V']:
    assert float(at(ref/'effects.csv',region=reg,mode=val,det=det,pair=pair,group='full')['G_min'])>0
for tag in ['grid','two','two_rematched']:
 entry=at(b1/'bias_levels.csv',region='west',arm='M',det='both',condition=tag)
 confirm(notes,[fmt(entry['bias']),format(int(entry['hits']),',')])
for check,cols in [(b0/'precision.csv',36),(b1/'precision.csv',30)]:
 data=rows(check)
 assert len(data)==cols and all(row['changed']=='0'for row in data)
print('Budget table, within-model changes, ideal-rim checks, and fixed vs rematched pairs verified.')

old=verified
for i in old:
 if list(map(float,new[i]))!=list(map(float,verified[i])):
  print(i,len(old[i]),len(new[i]),len(verified[i]),'changed',[(x,y)for x,y in zip(old[i],new[i])if x!=y][:6],'diff',[(x,y)for x,y in zip(new[i],verified[i])if float(x)!=float(y)][:6]);print(new[i][:14],verified[i][:14])
print(sum(map(len,old.values())),sum(map(len,new.values())),sum(map(len,verified.values())))
assert all(list(map(float,new[i]))==list(map(float,verified[i])) for i in new)
js(G/'verified43-base.json',{'numeric_result_fields_per_table':{(12 if i==0 else i if i<12 else i+1):len(r)for i,r in old.items()},'vs_replay':sum(map(len,new.values())),'per_body_macro_check':36,'inputs':sha(G/'replay/inputs.npz')})
def pull(name,**kv):
 ans=[x for x in rows(G/'more'/(name+'.csv')) if all(x[k]==w for k,w in dict(tol='25',region='east',**kv).items())]
 assert len(ans)==1
 return ans[0]
v1=pull('summary',arm='V')
assert [int(v1[k]) for k in ['large','ref_large','down','up','hits','retained','pred_large']]==[31,136,26,4,404,110,114]
assert round(float(v1['median_abs_gap']),2)==11.82
assert [round(100*(620-x)/620,2) for x in (136,110)]==[78.06,82.26]
for det,nb,delta in [('contrast',10,[6.3,6.1,6.4]),('vote',9,[2.5,1.0,3.5]),('pooled',19,[4.4,3.55,4.95])]:
 z=pull('paired',pair='A-M',detector=det)
 assert int(z['wins'])==nb and int(z['losses'])==0 and [float(z[k]) for k in ['gain','gain_lo','gain_hi']]==delta
 z=pull('abs_difference',pair='A-V',detector=det)
 assert float(z['min_diff'])<0 and ((float(z['max_diff'])<0)==(det!='pooled'))
assert pull('paired',pair='A-M',detector='pooled')['always_wins']=='17'
for key,m in [('A',[33.08,18.72,28.69,26.89,56.85]),('V',[36.19,14.29,26.80,28.22,63.61])]:
 vals=[float(pull('detectors',arm=key,detector=t)['pct']) for t in ('contrast','vote')]+[float(pull('weights',arm=key,weighting=t)['pct'])for t in ('list','hit')]+[100*float(pull('weights',arm=key,weighting='hit')['contrast_hit_weight'])]
 assert [round(z,2)for z in vals]==m
for key,exp in [('A',[8.99,16.22]),('A0',[9.55,20.66]),('V',[19.01,38.88])]:
 dif=[round(float(q['P'])-float(q[key]),2) for q in rows(G/'more/initialization.csv') if q['region'] in ('Mars_W','Moon')]
 assert len(dif)==4 and [min(dif),max(dif)]==exp
assert len(new)==29 and sum(map(len,new.values()))==1524
print('OK')

# Check the direction and scope of the claims in the first eight pages.
from math import isclose
vals={r['key']:r for r in rows(G/'replay/recomputed.csv')}
def triplet(k):
 return [float(vals[k]['v'+i]) for i in '123']
def same(x,y):return isclose(x,y,abs_tol=1.e-6)
for site in ['lunar','mola']:
 for model in ['CNN','d3','momo']:
  pre='gaps/'+site+'/'+model+'/'
  diff,low,high=triplet(pre+'V-M')
  assert (low>0 if model=='CNN' else high<0)
  assert same(triplet(pre+'A-V')[0],-diff+triplet(pre+'H-M')[0]+triplet(pre+'A-H')[0])
controls=[triplet(k) for k in vals if k.startswith('init/')]
assert len(controls)==4 and min(x[1]for x in controls)>0
assert [round(x,2)for x in [min(z[0]for z in controls),max(z[0]for z in controls)]]==[19.01,38.88]
for region in ['east','west']:
 for model in ['d3','momo']:
  cb={arm:float(vals['bins/'+region+'/'+model+'/'+arm+'/full/all']['v4']) for arm in 'AMVP'}
  assert cb['P']>max(cb['A'],cb['M'],cb['V'])
  if model=='d3':
   for arm in 'MV':
    dx,low,hi=triplet('correct/'+region+'/d3/all/A-'+arm)
    assert same(cb['A']-cb[arm],dx) and low>0
z=at(G/'refit/effects.csv',region='east',mode='grid',pair='A-M',group='upper',det='both')
gain,rec,corr=[float(z[k])for k in ('G_base','R_base','C_base')]
assert (gain,rec,corr)==(4.40,3.15,1.25) and same(gain,rec+corr)
assert [float(z[k]) for k in ('G_min','G_max')]==[3.55,4.95]
assert [float(pull('summary',arm=k)['kept_avg'])for k in 'MAVP']==[7.1,11.5,5.5,18.2]
assert round(100*114/404,2)==28.22 and round(100*31/106,2)==29.25
assert round(100*(136/404-31/106),2)==4.42 and round(100*(4-26)/404,2)==-5.45
assert all(k in base for k in ['4.40','3.15','1.25','28.22','29.25','5.50','4.42','5.45'])
print("Q1, Q2 and Q3 checked against paired estimates, fixed-list bounds and site counts.")
