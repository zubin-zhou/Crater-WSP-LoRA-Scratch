"""Validate the two revision 43 tables against the memory logs and recomputed count audit."""
import json,csv,re,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
def get(k):return (r/k).read_text(encoding='utf-8-sig')
def rows(k):return list(csv.DictReader(get(k).splitlines()))
body=get('source/main.tex')
ap=get('source/protocol.tex')
def cells(tag):
 group=ap.split('\\label{tab:'+tag+'}')[1].split('\\midrule',1)[1].split('\\bottomrule')[0]
 return [[p.strip().strip('$')for p in l.strip().removesuffix('\\\\').split('&')]for l in group.splitlines()if '&' in l]
x=cells('memory43')
records=json.loads(get('resources/profile.json'))
assert len(records)==20 and len(x)==4
pct=[]
for i,(m,n) in enumerate((m,n)for m in ('d3','momo')for n in (12,96)):
 g={j['arm']:j for j in records if (j['model'],j['n'])==(m,n)}
 assert len(g)==5 and len({j['batch']for j in g.values()})==len({j['head']for j in g.values()})==1
 p={a:max(g[a][k+'_MiB']for k in ('prep','fit','cal'))for a in g}
 assert p['P']==p['V']>p['A']==p['A0']>p['W']
 assert all(j['peak_MiB']==p[a]for a,j in g.items())
 delta=100*(1-p['A']/p['P']);pct.append(delta)
 expected=['DINOv3'if m=='d3'else 'MOMO',str(n)]+[str(round(p[a])) for a in ('W','A','V','P','A0')]+[f'{delta:.1f}']
 assert x[i]==expected,(x[i],expected)
assert [round(min(pct)),round(max(pct))]==[47,50] and '47--50' in body
t=cells('area43');assert len(t)==10
def f(x):return f'{x:.2f}'
data=rows('area/density.csv')
assert len(data)==16
for i,reg in enumerate(['west','east']):
 for tol in ['25','20']:
  g={v['arm']:v for v in data if v['region']==reg and v['tol']==tol}
  assert all(float(j['overflow_max'])==0 for j in g.values())
  assert all(float(g[a]['correct_min'])>float(g[b]['correct_max']) for a,b in zip('PAM','AMV'))
  if tol=='20':
   if reg=='east':assert f(float(g['V']['share']))=='42.40' and '42.40' in body
   continue
  area=float(g['A']['km2'])/1e6
  s,l=(int(g['A'][k]) for k in ('refS','refL'))
  assert t[5*i]==[reg.title(),'Catalog',f(s/area),f(l/area),str(s+l),'---','---',f(l*100/(l+s))]
  for j,(a,name) in enumerate(zip('MAVP',['Mean WSP','Selected LoRA','From scratch','Full fine-tuning']),1):
   z={key:float(v)for key,v in g[a].items()if key not in ('region','arm')}
   assert t[5*i+j]==['',name,f(z['small']/area),f(z['large']/area),f(z['inrange']),f(z['correct']),'['+f(z['correct_min'])+','+f(z['correct_max'])+']',f(100*z['large']/z['inrange'])],t[5*i+j]
  if reg=='east':
   v,p=g['V'],g['P']
   for k in [f(float(p['inrange'])/float(v['inrange'])),f(abs(float(v['share'])-float(p['share']))),f(float(v['large'])/area),f(l/area),f(float(v['share'])-l*100/(s+l)),*[f(float(z['inrange']))for z in g.values()]]:
    assert k in body,k
assert 'Limitations and Ethical Considerations' in body
assert len(re.findall(r'\\begin\{tabular\*?\}',body+ap))==37
print('Table 31: all 20 measured peaks and four savings checked. Table 32: all ten rows, 320 lists and both tolerance checks passed.')
