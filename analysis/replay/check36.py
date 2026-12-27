"""Check the 139 numeric cells in Tables 21--24 after rebuilding results."""
import csv,json,re
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(n):
 with (D/(n+'.csv')).open(encoding='utf8')as f:return list(csv.DictReader(f))
X=rows('printed36');trace=[];rr=['west','east'];tt=['25','20']
def compare(i,k,values):
 items=[x for x in X if int(x['table'])==i and int(x['row'])==k]
 assert len(items)==len(values),(i,k,len(items),len(values))
 for cell,v in zip(items,values):
  printed=cell['printed'];a=float(printed);b=float(v)
  assert abs(a-b)<=.00500001,(i,k,a,b)
  trace.append({**cell,'checked':b})
cnt={(x['region'],x['tol'],x['group']):x for x in rows('tolerance/contrasts')if x['pair']=='A-M'}
lev={(x['region'],x['tol'],x['route']):x['correct']for x in rows('tolerance/levels')if x['group']=='upper'}
for j,(r,t)in enumerate((r,t)for r in rr for t in tt):
 c=cnt[r,t,'upper']
 compare(21,j,[lev[r,t,u]for u in ['M','A','V','H','P']]+[c[n]for n in ['R_base','C_base','G_min','G_max','B_min','B_max']])
for j,(r,g) in enumerate((r,g)for r in rr for g in ['common','lost','never']):
 c=cnt[r,'25',g]
 compare(22,j,[c['n'],c['bands']]+[cnt[r,t,g][n]for t in tt for n in ['G_base','B_min','B_max']])
st={(x['system'],x['metric']):x for x in rows('stages/tests45') if x['contrast']=='M-V'}
for j,m in enumerate(['CNN','d3','momo']):
 compare(23,j,[st[m,a]['pp'] for a in ['all_hit','complete_hit','complete_correct']]+[st[m,a][n]for a in ['coverage_change','bin_change']for n in ['pp','low','high']])
q={v['arm']:v for v in rows('stages/ledger')if v['strip']=='east'}
for j,u in enumerate(['M','A','V','P']):
 compare(24,j,[q[u][k]for k in ['large_proposals','complete_large','complete_small','partial','unmatched']])
 assert abs(float(q[u]['complete_large'])-float(lev['east','25',u]))<1e-9
with (D/'verified36.csv').open('w',newline='',encoding='utf8')as f:
 w=csv.DictWriter(f,fieldnames=list(trace[0]));w.writeheader();w.writerows(trace)
assert len(trace)==len(X)==139
print('Tables 21-24 verified:',len(trace),'numeric cells.')
