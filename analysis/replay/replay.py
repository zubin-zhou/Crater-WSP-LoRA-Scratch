"""AI4PS v37. Offline recomputation from counts, not a training pipeline."""
from pathlib import Path
import os,sys,csv,hashlib,json,itertools
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
if not __debug__: raise RuntimeError("Run without -O")
base=Path(__file__).resolve().parent
if (base/'checksums.json').is_file():
 for k,h in json.loads((base/'checksums.json').read_bytes()).items():
  assert hashlib.sha256((base/k).read_bytes()).hexdigest()==h,k
import runpy
runpy.run_path(str(base/'check_splits.py'))
with np.load(base/'inputs.npz',allow_pickle=False) as f: X=dict(f)
results={}
def record(*args):
 k='/'.join(str(x)for x in args[:-1])
 assert k not in results,k
 results[k]=np.atleast_1d(args[-1]).astype(float).tolist()
def weights(seed):
 rng=np.random.default_rng(seed)
 def draw(n):
  return np.vstack((np.ones(n),rng.multinomial(n,[1/n]*n,10000)))
 return draw
def estimate(hits,n,divisor):
 den=bw@n;num=((dw@(hits/divisor))*bw).sum(axis=1)
 return 100*num/np.where(den>0,den,np.nan)
def family(label,pairs):
 a=np.stack(list(pairs.values()),axis=1)
 a=a[np.isfinite(a).all(1)]
 sd=a[1:].std(0);assert min(sd)>0
 q=np.quantile((abs(a[1:]-a[0])/sd).max(1),0.95)
 for keys,val,err in zip(pairs,a[0],sd):
  record(label,*keys,[val,val-q*err,val+q*err])
 print('%-19s %3d contrasts  %5d draws  multiplier %.6f'%(label,len(pairs),len(a)-1,q))
T=['lunar','mola','mercury','ceres']
for t in T:
 for s in ['118','120']:record('geometry',s+t,X['geo/'+s+t])
for seed,kind,divisor,arms in [(193,'multi',24,'WTICDGAVB'),(198,'mid',8,'GFW')]:
 gen=weights(seed);dw=gen(5)/5
 summaries={}
 for t in T:
  n=X['group/'+t];bw=gen(len(n)) if t!='ceres' else np.hstack((gen(10),gen(10)))
  for prod,tiles,k in itertools.product('HP',[12,96],arms):
   hits=X[f'{kind}/{prod}/{tiles}/{t}/{k}']
   summaries.setdefault((prod,tiles,k),[]).append(estimate(hits,n,divisor))
 r={k:np.mean(v,axis=0)for k,v in summaries.items()}
 for (prod,tiles,k),v in r.items():record(kind,prod,tiles,k,v[0])
 tests={'primary':'WA WV TA TV IA IV CA CV DA DV','mechanism':'GW AB AG BW AG-BW DC DB CW','secondary':'WB TB IB CB GV'} if seed==193 else {'head':'GF FW GW'}
 for label,ks in tests.items():
  pairs={}
  for p,pair in itertools.product('HP',ks.split()):
   def delta(h,ab):return r[p,h,ab[0]]-r[p,h,ab[1]]
   def gap(h):return delta(h,'AG')-delta(h,'BW') if pair=='AG-BW' else delta(h,pair)
   for n in [12,96,'change']:pairs[p,pair,n]=gap(96)-gap(12) if n=='change' else gap(n)
  family(label,pairs)
gen=weights(223);dw=gen(5)/5
gaps={};effects={};bycap={};levels={}
for t in ['mola','lunar']:
 n=X['group/'+t];bw=gen(len(n));q={}
 for m in ('CNN','d3','momo'):
  for k in 'MVAH':
   h=X[f'matched/{t}/{m}/{k}']
   q[m,k]=estimate(h.sum(1),n,24)
   record('matched',t,m,k,q[m,k][0])
   if m!='CNN':levels[t,m+'-CNN',k]=q[m,k]-q['CNN',k]
   for i in range(3):q[m,k,i]=estimate(h[:,i],n,8)
  for gap in ['V-M','A-V','A-M','A-H','H-M']:
   a,b=gap.split('-');gaps[t,m,gap]=q[m,a]-q[m,b]
   if m!='CNN':effects[t,m+'-CNN',gap]=gaps[t,m,gap]-gaps[t,'CNN',gap]
   if gap in ['V-M','A-V']:
    for i in range(3):bycap[t,m,gap,i]=q[m,a,i]-q[m,b,i]
family('levels',levels);family('gaps',gaps);family('interaction',effects);family('bycap',bycap)
gen=weights(224);dw=gen(5)/5
west=gen(14);moon=gen(16)
primary={};secondary={};east={}
for t in ['Mars_W','Moon','Mars_E']:
 bw=moon if t=='Moon' else west
 for m in ['d3','momo']:
  q={}
  for k in ('P','V','H0','A0','H','A','W','K'):
   q[k]=estimate(X[f'start/{t}/{m}/{k}'],X['den/'+t],12)
   record('start',t,m,k,q[k][0])
   if k=='P':continue
   if t=='Mars_E' and k not in ('V','A','A0','H0'):continue
   fam=east if t=='Mars_E' else primary if k=='V' else secondary
   fam[t,m,'P-'+k]=q['P']-q[k]
family('init',primary);family('controls',secondary);family('east',east)
# Secondary contrasts on the two previously examined grayscale surveys.
gen=weights(1223);dw=gen(5)/5
source={}
for target,t in [('mola','Mars_W'),('lunar','Moon')]:
 n=X['den/'+t];bw=gen(len(n))
 for model in ('d3','momo'):
  q={a:estimate(X[f'start/{t}/{model}/{a}'],n,12) for a in ['W','K','H','A','H0','A0']}
  for a,b in [('W','H0'),('K','H0'),('H','H0'),('A','A0'),('A','H'),('A0','H0'),('H','W'),('H','K')]:
   source[target,model,a+'-'+b]=q[a]-q[b]
  source[target,model,'interaction']=q['A']-q['H']-q['A0']+q['H0']
family('source',source)
for seed in [227,229]:
 gen=weights(seed);dw=gen(5)/5;bw=gen(14)
 pairs={};direction={}
 for strip in ['west','east']:
  for m in ['CNN','d3','momo']:
   arms=('WAVM' if strip=='west' else 'WAV') if m=='CNN' else 'MAVP'
   q={};lists=40 if m=='CNN' else 20
   for a in arms:
    x=X[f'bin/{strip}/{m}/{a}']
    assert np.array_equal(x[...,1],x[...,2]+x[...,3])
    for size,ix in [('all',[0,1]),('small',[0]),('large',[1])]:
     for region,band in [('full',slice(0,3)),('partial',slice(3,4))]:
      y=x[:,ix,band].sum((1,2))
      n=y[0,:,0]/(lists/5)
      assert (y[:,:,0]==n*lists/5).all()
      if region=='full':q[a,size]=estimate(y[:,:,2],n,lists/5)
      if seed==227:
       total,hit,same,cross,signed,absolute=y.sum((0,1))
       record('bins',strip,m,a,region,size,[total/lists,lists,100*hit/total,100*same/total,100*cross/total,100*(total-hit)/total,signed/hit,absolute/hit,hit])
       if region=='full':record('counts',strip,m,a,size,np.array([total,same,cross,total-hit])/lists)
    if seed==229 and a!='P':
     for j,label in enumerate(('near','mid')):
      v=[]
      for l in [0,1]:
       y=x[:,l,j];v.append(estimate(y[:,:,3],y[0,:,0]/(lists/5),lists/5))
      direction[strip,m,a,label]=v[1]-v[0]
   for size in ['all','small','large']:
    if seed==227:
     keys=['V-W','A-V','A-W'] if m=='CNN' else ['V-M','A-V','A-M']
     if m=='CNN' and strip=='west':keys+=['V-M','A-M']
    else:keys=['P-A','P-V'] if m!='CNN' else []
    for a,b in [pair.split('-')for pair in keys]:
     pairs[strip,m,size,a+'-'+b]=q[a,size]-q[b,size]
 family('correct' if seed==227 else 'full',pairs)
 if direction:family('boundary',direction)
for name in 'SWLGA':
 ready,first,recall=X['cost/'+name].mean(0)
 if name=='S':base_seconds=ready
 uses=0 if name=='S' else int((first-ready)/(base_seconds-ready))+1
 record('cost',name,[recall,ready,first,uses])
for k,v in X.items():
 if k.startswith('rep/'):record(k,v.mean(0))
if (base/'targets.json').exists():
 targets=json.loads((base/'targets.json').read_bytes())
 assert set(results)==set(targets)
 for k,x in results.items():np.testing.assert_allclose(x,targets[k],rtol=0,atol=1.2e-6,err_msg=k)
 print('Validated',len(targets),'rows against frozen targets.')
dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path('recomputed.csv')
with dest.open('w',newline='',encoding='utf8')as f:
 w=csv.writer(f);w.writerow(['key']+['v'+str(i)for i in range(1,10)])
 for k,v in sorted(results.items()):w.writerow([k]+v+['']*(9-len(v)))
print('Table 4, scratch minus mean, pp. Values are estimates and simultaneous 95% limits.')
for k,v in results.items():
 if k.startswith('gaps/') and k.endswith('V-M'):print(k,' '.join('%+.2f'%a for a in v))
print('Written',dest)

# Link the three questions at full precision. No additional interval family.
def value(key):return results[key][0]
derived=[]
for target in ('mola','lunar'):
 for m in ('CNN','d3','momo'):
  t=f'{target}/{m}'
  def gap(pair):return value('gaps/'+t+'/'+pair)
  source,update,scratch=gap('H-M'),gap('A-H'),gap('V-M')
  np.testing.assert_allclose([source+update,source+update-scratch],[gap('A-M'),gap('A-V')],rtol=0,atol=1e-9)
  derived.extend([['Q2/'+t+'/'+tag,z,'pp'] for tag,z in [('H-M',source),('A-H',update),('V-M',scratch),('A-M',source+update),('A-V',source+update-scratch)]])
  if m!='CNN':
   def change(k):return value(f'levels/{target}/{m}-CNN/{k}')
   np.testing.assert_allclose(change('A')-change('V'),value(f'interaction/{target}/{m}-CNN/A-V'),atol=1e-9,rtol=0)
   for k in ('A','V'):derived.append([f'Q1/{t}/vs-CNN/{k}',change(k),'pp'])
   derived.append([f'Q1/{t}/vs-CNN/A-V',change('A')-change('V'),'pp'])
def eastern(a,size):return results[f'counts/east/d3/{a}/{size}']
for a in 'VMAP':
 n,same,cross,miss=eastern(a,'large')
 up=eastern(a,'small')[2]
 assert n==31 and abs(n-same-cross-miss)<1e-9
 np.testing.assert_allclose(100*(same+cross)/n,results[f'bins/east/d3/{a}/full/large'][2],atol=1e-9,rtol=0)
 for k,x in [('matched-large',same+cross),('cross-down',cross),('correct-large',same),('cross-up',up),('fitted-large-among-matches',same+up)]:
  derived.append([f'Q3/east/d3/{a}/{k}',x,'sites per list'])
for b in 'MV':
 n,y,c,u=eastern('A','large')
 _,z,d,v=eastern(b,'large')
 np.testing.assert_allclose(v-u+d-c,y-z,atol=1e-9,rtol=0)
 np.testing.assert_allclose(100*(y-z)/n,value(f'correct/east/d3/large/A-{b}'),atol=1e-9,rtol=0)
 for k,x in [('extra-matches',v-u),('fewer-down',d-c),('extra-correct',y-z)]:
  derived.append([f'Q3/east/d3/A-{b}/{k}',x,'sites per list'])
sizes=[row for key,row in results.items() if key.startswith('bins/') and key.endswith('/full/all') and '/P/' not in key]
assert len(sizes)==19 and all(row[6]<0 for row in sizes)
for f in (min,max):derived.append(['Q3/matched/signed-error/'+f.__name__,f(row[6]for row in sizes),'percent'])
for k,z,unit in derived:
 if k.startswith(('Q1/mola/d3/','Q3/east/d3/A/','Q3/east/d3/A-M/')):print(k,'%+.2f'%z,unit)
with dest.with_name(dest.stem+'-linked.csv').open('w',newline='',encoding='utf8')as f:
 w=csv.writer(f);w.writerow(['derived','value','unit']);w.writerows(derived)
