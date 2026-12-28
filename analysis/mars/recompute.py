import json,numpy as np
from pathlib import Path
Q=Path(__file__).resolve().parent
names=['W','A','V','P'];counters={}
packed=json.loads((Q/'blocks.json').read_bytes())
for k,t in packed.items():
 counters[int(k[0]),int(k[1])]=(t['meta'],{n:np.asarray(v)for n,v in t['base'].items()},{tuple(n.split('_')):np.asarray(v)for n,v in t['counts'].items()})
rng=np.random.default_rng(296)
draw=np.vstack([np.ones((12,5)),rng.multinomial(5,[.2]*5,20000)])/5
blocks=np.vstack([np.ones(11),np.ones((11,11))-np.eye(11),rng.multinomial(11,[1/11]*11,20000)])
def safe(a,b):return np.divide(a,b,out=np.full_like(b,np.nan,dtype=float),where=b>0)
def side(area,zone,name):
 meta,base,data=counters[area,zone]
 den=lambda k:blocks@base[k]
 cnt=lambda k:((draw@data[name,k].mean(1))*blocks).sum(1)
 return dict(correct=100*safe(cnt('correct'),den('complete')),recall=100*safe(cnt('hits'),den('all')),wrong=100*safe(cnt('wrong'),den('complete')),miss=100*safe(cnt('miss'),den('complete')),clarge=100*safe(cnt('retained'),den('clarge')),density=safe(cnt('recovered'),den('area')),truth=safe(den('large'),den('area')),small=safe(cnt('recoveredS'),den('area')),trueSmall=safe(den('small'),den('area')),loss=safe(cnt('missL'),den('area')),cross=safe(cnt('up')-cnt('down')-cnt('out'),den('area')))
def point(y):return {k:float(v[0])if np.isfinite(v[0])else None for k,v in y.items()}
results={};descs={}
for zone in [0,1]:
 arms={};combined={}
 for name in names:
  a,b=[side(i,zone,name)for i in [0,1]]
  estimate=b['density']-a['density'];truth=b['truth']-a['truth'];err=estimate-truth
  assert np.allclose(err,a['loss']-b['loss']+b['cross']-a['cross'])
  combined[name]=dict(correct=(a['correct']+b['correct'])/2,recall=(a['recall']+b['recall'])/2,estimate=estimate,truth=truth,bias=err,absolute=abs(err),miss_component=a['loss']-b['loss'],cross_component=b['cross']-a['cross'])
  arms[name]=dict(A=point(a),B=point(b),avg=point(combined[name]),leaveout_bias=err[1:12].tolist())
 results[zone]=dict(regions=[counters[i,zone][0]for i in (0,1)],arms=arms)
 if zone==0:
  for name in ['W','V']:
   for k in ['correct','absolute']:descs['A-'+name+'_'+k]=combined['A'][k]-combined[name][k]
z=np.stack(list(descs.values()))
valid=np.isfinite(z[:,12:]).all(0)
B=z[:,12:][:,valid];se=np.std(B,axis=1,ddof=1)
ok=dict(correct=all(u['complete']>=30 for u in results[0]['regions']),absolute=all(u['large']>=15 and u['bands']>=6 for u in results[0]['regions']))
test=valid.mean()>=.99 and np.all(se>0)
critical=float(np.quantile(np.max(abs(B-z[:,0,None])/se[:,None],axis=0),.95))if test else None
out={}
for j,k in enumerate(descs):
 x=z[j,0]
 y=z[j,1:12];out[k]=dict(effect=x,leave_range=[np.nanmin(y),np.nanmax(y)],ci=[x-critical*se[j],x+critical*se[j]]if test and ok[k.split('_')[1]]else None)
final=dict(whole=results[0],units=results[1],eligible=ok,valid=int(valid.sum()),critical=critical,contrasts=out)
(Q/'recomputed.json').write_text(json.dumps(final,indent=2,allow_nan=False))
print(results[0]['regions'],ok,valid.sum())
for zone in [0,1]:
 for n in names:print(zone,n,{k:round(v,3)for k,v in results[zone]['arms'][n]['avg'].items()})
print(out)
