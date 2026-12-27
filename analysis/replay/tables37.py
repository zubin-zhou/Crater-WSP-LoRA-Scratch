"""Regenerate the values in Tables 25--27 from replayed per-list summaries."""
from pathlib import Path
import csv,sys
D=Path(__file__).resolve().parent
p=Path(sys.argv[1])if len(sys.argv)>1 else D/'diagnostics'
def rows(n):return list(csv.DictReader((p/(n+'.csv')).read_text(encoding='utf8').splitlines()))
b={(q['region'],q['condition'],q['pair'],q['group']):q for q in rows('bounds')}
c={(q['region'],q['route']):q for q in rows('composition')}
m={(q['region'],q['route']):q for q in rows('inventory')}
def fs(q,keys):return [float(q[o])for o in keys.split()]
def rowdata():
 for r in ['west','east']:
  for t in ['base','center','diameter','both']:
   w=lambda group:b[r,t,'A-M',group]
   yield 25,r,t,(fs(w('upper'),'G_base R_base C_base')+fs(w('eligible25'),'B_min B_max')+fs(w('lost'),'G_base R_base C_base B_min B_max'))
 for r in ['west','east']:
  for key in ['A-M','A-V','M-V','P-A','P-A0']:
   z=b[r,'base',key,'upper']
   yield 26,r,key,fs(z,'G_base G_min G_max R_base R_min R_max C_base C_min C_max')
 for r in ['west','east']:
  for arm in ['M','A','V','P']:
   x=c[r,arm];y=m[r,arm]
   a,h=fs(x,'pred_large hits')
   u,v=fs(y,'small_L large_S')
   j=a+20*(v-u)
   assert abs(j-20*(float(y['large_L'])+v))<1e-8
   assert abs(100*(a-j)/h-float(x['crossing']))<1e-8
   assert abs(float(x['gap'])-float(x['composition'])-float(x['crossing']))<1e-8
   yield 27,r,arm,[h,j,20*v,20*u,a]+fs(x,'pooled_pct low high composition crossing gap')
def expanded():
 for i,r,k,values in rowdata():
  for no,v in enumerate(values):
   yield [str(i),r,k,str(no+1),str(round(v)) if i==27 and no<5 else f'{v:.2f}']
if __name__=='__main__':
 assert __debug__
 exp=list(csv.reader((D/'printed37.csv').read_text(encoding='utf8').splitlines()))[1:]
 actual=list(expanded())
 assert len(exp)==len(actual)==258
 for a,t in zip(exp,actual):
  assert a[:4]==t[:4] and abs(float(a[4])-float(t[4]))<1e-8,(a,t)
 with (D/'verified37.csv').open('w',encoding='utf8',newline='')as f:
  z=csv.writer(f);z.writerow(['table','strip','contrast','position','verified']);z.writerows(actual)
 print('Verified Tables 25-27:',len(actual),'cells.')
