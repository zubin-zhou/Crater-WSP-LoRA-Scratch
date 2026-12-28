from pathlib import Path
import numpy as np,json,hashlib,sys
T=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
if not __debug__: raise RuntimeError("Enable assertions")
for name,digest in {'bands.npz': '304b70d685a1e533f18b6f6bb1ff497e0b49cee94d7f4cc98109e8144fb7303f', 'fixed.npz': 'fea0d7eb9cde20ffa764e96b91338311593c6205a6a094ab5e44a6b3901f049c', 'reference.json': '246483898bd6dd3ea847d97d5dc902e1ae79d997b45bafce247f5a64ec53a729'}.items():
 assert sha(T/name)==digest,name
expected=json.loads((T/'reference.json').read_bytes())
r={}
q=np.load(T/'bands.npz')
rng=np.random.default_rng(332)
rep=20000
def weights(n):return np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,rep)])
draw=weights(5)/5
bl=[weights(14),weights(11)]
def boot(y,t):
 a=y.reshape(5,2,-1).mean(1)
 return ((draw@a)*bl[t//2]).sum(1)
groups=[[0],[1],[0,1],[2]]
def tt(z):
 good=np.isfinite(z).all(1)
 assert good.mean()>=.99
 sd=z[good][1:].std(axis=0,ddof=1)
 assert sd.min()>0
 crit=np.quantile(np.max(abs((z[good][1:]-z[0])/sd),axis=1),.95)
 return dict(critical=float(crit),valid=int(good.sum()-1),results=np.stack([z[0],z[0]-crit*sd,z[0]+crit*sd],1).tolist())
r['regions']=[]
B=[]
for t in range(4):
 d=q['d'+str(t)];y=q['y'+str(t)];n=q['n'+str(t)]
 den=d.sum(1);whole,big,large,area,cat=den
 cell=[]
 for gs in groups:
  s=y[gs].mean((0,2)).sum(-1)
  right,hits,hh,lg,ret,got,miss,up,down=s[:,0,:].T
  assert np.allclose(large-miss+up-down,got)
  cell.append(dict(length=n[gs].mean((0,2)).tolist(),low=n[gs].min((0,2)).tolist(),empty=(n[gs]==0).sum((0,2)).tolist(),recall=(100*hits/cat).tolist(),correct=(100*s[:,:,0]/whole).tolist(),share=(100*lg/hh).tolist(),retained=ret.tolist(),density=(got/area).tolist(),miss=(miss/area).tolist(),cross=((up-down)/area).tolist()))
 r['regions'].append(dict(den=den.tolist(),share=100*big/whole,truth=large/area,cells=cell))
 B.append(np.array([[100*boot(y[gs,j,:,0,0,:].mean(0),t)/(bl[t//2]@d[0])for j in range(4)]for gs in groups]))
B=np.array(B)
diff=[];r['pairs']=[]
for t in [0,2]:
 u,v=r['regions'][t:t+2];truth=v['truth']-u['truth']
 pair=(B[t]+B[t+1])/2
 cells=[]
 for g in range(4):
  x,z=u['cells'][g],v['cells'][g]
  def sub(k):return np.subtract(z[k],x[k])
  er=sub('density')-truth
  assert np.allclose(er,-sub('miss')+sub('cross'))
  vals=(np.array(x['correct'])+z['correct'])/2
  assert np.allclose(pair[g,:,0],vals[:,0])
  cells.append(dict(scores=vals.tolist(),recall=((np.array(x['recall'])+z['recall'])/2).tolist(),error=er.tolist(),loss=(-sub('miss')).tolist(),cross=sub('cross').tolist()))
 r['pairs'].append(dict(truth=truth,cells=cells))
 for x,y in [(1,0),(1,2),(0,2)]:
  old=pair[2,x]-pair[2,y];new=pair[3,x]-pair[3,y];diff.extend([old,new,new-old])
r['primary']=tt(np.array(diff).T)
F=q['F']
r['flow_boot']=tt(np.array([boot(F[gs,:,j,:].mean(0),1) for gs in groups[2:] for j in range(4)]).T)

scores=[]
for name,pair in zip(['East-west','B-A'],r['pairs']):
 for label,cell in zip(['Ring','Vote','Original','Arc'],pair['cells']):
  row=np.column_stack([np.array(cell['scores'])[:,[0,3]],np.abs(cell['error'])])
  scores.extend(row)
  print('29',name,label,*['%.2f'%n for n in row.T.flat])
np.testing.assert_allclose(scores,expected['table29'],atol=1e-7,rtol=0)
out=np.array(r['primary']['results'])
np.testing.assert_allclose(out,expected['table30'],atol=1e-7,rtol=0)
for name,row in zip(['Strips','A/B'],out.reshape(2,3,9)):
 for label,x in zip(['LoRA-WSP','LoRA-scratch','WSP-scratch'],row):
  print('30',name,label,*['%.2f'%n for n in x])
print('East arc recovery, correction, difference, gain',r['flow_boot']['results'][4:])
blocks=np.load(T/'fixed.npz')
regions=['west','east']
den=blocks
groups=['full','upper']
pairs=['A-M','A-V','M-V']
cond=['grid','native','wide']
np.testing.assert_array_equal(blocks['movement'],[[36720,0,0],[36720,63,16]])
print('G1 proposals and crossings',blocks['movement'][:,0],blocks['movement'][:,1:].sum(1))
rng=np.random.default_rng(248)
a=rng.multinomial(5,[.2]*5,size=10000)
b=rng.multinomial(14,[1/14]*14,size=10000)
w=(a[:,:,None]*b[:,None,:]).reshape(-1,70)
valid=np.logical_and.reduce([(b@den[r].T>0).all(1)for r in regions])
raw=[];effects0=[];selections=[]
for r in regions:
 for gi,g in enumerate(groups):
  for pi,pair in enumerate(pairs[:3]):
   for q in ([0,3]if pi==0 and gi==1 else [0]):
    vals=[blocks['/'.join((r,t,pair,g))][...,int(q==3)]for t in cond]
    for j,u in enumerate(vals+[vals[1]-vals[0],vals[2]-vals[0]]):
     num=w[valid]@u.reshape(-1)/20
     est=u.sum()/20
     if q==0:
      num=100*num/(b[valid]@den[r][gi]);est=100*est/den[r][gi].sum()
     raw.append(num);effects0.append(est)
     selections.append(dict(region=r,group=g,pair=pair,metric='correct_pp' if q==0 else 'R_minus_C',mode=(cond+['native-grid','wide-grid'])[j]))
     for i in (0,1,200,1002,9898):
      if not valid[i]:continue
      ia=np.repeat(np.arange(5),a[i]);ib=np.repeat(np.arange(14),b[i])
      v0=u[ia][:,ib].sum()/20
      if not q:v0=100*v0/den[r][gi][ib].sum()
      assert abs(v0-num[valid[:i].sum()])<1.e-8
mat=np.array(raw).T;assert mat.shape==(valid.sum(),70)
base=np.array(effects0)
sd=mat.std(0);nz=sd>1.e-10
crit=np.quantile(np.max(np.abs(mat[:,nz]-base[nz])/sd[nz],axis=1),.95)
for i,z in enumerate(selections):
 z.update(estimate=base[i],lo=base[i]-crit*sd[i],hi=base[i]+crit*sd[i],sd=sd[i])

fixed=np.array([[i[k]for k in ('estimate','lo','hi')] for i in selections])
np.testing.assert_allclose(fixed,expected['fixed'],atol=1e-7,rtol=0)
for i,row in zip(selections,fixed):
 if i['pair']=='A-M' and i['group']=='full' and i['mode'] in ('native','wide'):
  print('G1',i['region'],i['mode'],*['%.2f'%n for n in row])
print('PASS Tables 29 and 30 plus 70 fixed-center contrasts')
