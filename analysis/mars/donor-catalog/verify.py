"""Independent arithmetic using draw-first contraction of integer counts."""
import json, hashlib
from pathlib import Path
import numpy as np
from replay import analyze
root=Path(__file__).resolve().parent
def verify(tag):
    result=analyze(tag)
    file=root/(tag+'.npz')
    audit=json.loads((root/(tag+'_qa.json')).read_bytes())
    assert hashlib.sha256(file.read_bytes()).hexdigest()==audit['data']
    X=np.load(file,allow_pickle=False)
    C,N=X['C'],X['N']
    bounds=np.array(audit['lo_hi_counts'])
    rng=np.random.default_rng(296)
    draw=rng.multinomial(5,[.2]*5,20000)
    blocks=rng.multinomial(11,[1/11]*11,20000)
    # Each region contains 20 paired lists for an arm. Bounds span
    # all maximum-cardinality assignments within each observed list.
    errors=[];samples=[];points=[];limits=[]
    for i,(key,rec) in enumerate(result['catalogs'].items()):
        n=N[i].sum(1)
        den=n[None,None,:,None,None,None]
        r=C[i].sum(-1)*100/den
        for k,val in [('mean',r.mean((2,3,4,5))),('regional',r.mean((3,4,5))),('detector',r.mean((2,3,4)))]:
            errors.append(float(abs(val-rec[k]).max()))
        if tag=='p1' and i==0:continue
        for j,rule in enumerate(C[i]):
            dist=np.array([np.mean([((draw@x.sum((1,2)))*blocks).sum(1)*5/(blocks@nv) for x,nv in zip(arm,N[i])],0) for arm in rule])
            for a,b in ([(5,1),(5,4)] if tag=='p0' else [(1,0),(1,2)]):
                samples.append(dist[a]-dist[b])
                points.append(np.mean(r[j,a]-r[j,b]))
                dif=bounds[i,j,a]-bounds[i,j,b,:,::-1]
                limits.append((dif*5/n[:,None]).mean(0))
    y=np.array(samples)
    points=np.array(points)
    se=y.std(1,ddof=1)
    cv=np.quantile((abs(y.T-points)/se).max(1),.95)
    target=np.array(list(result['contrasts'].values()))
    test=np.stack([points,points-cv*se,points+cv*se],axis=1)
    errors.append(float(abs(test-target[:,:3]).max()))
    lo,hi=np.array(limits).T
    assert np.all(lo<=points+1e-8) and np.all(hi>=points-1e-8)
    assert max(errors)<1e-9
    return dict(max_abs_error=max(errors),assignment_bounds=dict(zip(result['contrasts'],np.array(limits).tolist())))
if __name__=='__main__':
    assert np.array_equal(np.load(root/'p0.npz')['C'][0,:,:5],np.load(root/'p1.npz')['C'][0])
    for tag in ['p0','p1']:
        print(tag,json.dumps(verify(tag)))
