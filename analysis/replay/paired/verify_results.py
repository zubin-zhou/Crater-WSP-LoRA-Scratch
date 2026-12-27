"""Recalculate the interval tables via block-level numerators and independent contractions."""
import os,sys,csv,hashlib,json
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Assertions required.")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(f):
 with (D/f).open(encoding='utf8')as g:return list(csv.DictReader(g))
x=np.load(D/'blocks.npz',allow_pickle=False)
rng=np.random.default_rng(233)
a=rng.multinomial(5,[.2]*5,size=10000)/5
b=rng.multinomial(14,[1/14]*14,size=10000)/14
def samples(block):
 return np.r_[block.mean(),((a@block)*b).sum(axis=1)]
def variation(r,m,p,key):
 if m=='d3-momo':return variation(r,'d3',p,key)-variation(r,'momo',p,key)
 base=r+'/'+m+'/'
 col=lambda ar:x['arm/'+base+ar]
 l,h=p.split('-');t=col(l);u=col(h);z=x['pair/'+base+p]
 assert np.array_equal(t[...,0],u[...,0])
 n=samples(t[...,0].sum(2))
 if key in ('up','down','correct_large','miss_large'):
  g=int(key!='up');i={'up':3,'down':3,'correct_large':2,'miss_large':1}[key]
  return (-100 if key=='miss_large'else 100)*samples(t[:,:,g,i]-u[:,:,g,i])/samples(t[:,:,g,0])
 raw=100*samples((t[...,2]-u[...,2]).sum(2))/n
 net=100*samples((z[...,5]-z[...,7]).sum(2))/n
 if key=='correct':return raw
 if key=='recovery':return raw-net
 if key=='repair':return net
 assert key in ('delta_signed','delta_mae')
 denom=samples((t[...,1]+u[...,1]-t[...,0]+z[...,0]).sum(2))
 start=9 if key=='delta_signed'else 11
 return (samples(z[...,start].sum(2))-samples(z[...,start+1].sum(2)))/denom
fields=rows('effects.csv');assert len(fields)==298
diff=[]
for family in sorted({f['family'] for f in fields}):
 s=[f for f in fields if f['family']==family]
 v=np.stack([variation(*[row[k] for k in ['region','model','contrast','metric']]) for row in s])
 assert np.isfinite(v).all()
 point=v[:,0];err=v[:,1:].std(axis=1)
 q=np.percentile(np.max(abs(v[:,1:]-point[:,None])/err[:,None],axis=0),95)
 ref=np.array([[float(f[k])for k in ['estimate','lo','hi']]for f in s])
 diff.append(float(abs(np.column_stack([point,point-err*q,point+err*q])-ref).max()))
assert max(diff)<1e-9
assert all(float(r['lo'])<=0<=float(r['hi'])for r in fields if r['metric']=='repair')
for z in rows('states.csv'):
 assert abs(sum(float(z[l+h])for l in 'UXC'for h in 'UXC')-int(z['sites']))<1e-9
if (D/'checksums.json').is_file():
 for f,h in json.loads((D/'checksums.json').read_bytes()).items():assert sha(D/f)==h,f
result=dict(checked=len(fields),cells=3*len(fields),maximum_error=max(diff),families=len(diff),states=120)
print(result)
if __name__=='__main__' and '--record' in sys.argv:(D/'verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
