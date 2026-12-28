from pathlib import Path
import numpy as np, json
root=Path(__file__).resolve().parent
def summarize(C,N):
    assert C.shape==(4,4,2,5,2,2,11) and N.sum(1).tolist()==[42,350]
    rng=np.random.default_rng(296)
    d=np.vstack([np.ones((12,5)),rng.multinomial(5,[.2]*5,20000)])/5
    b=np.vstack([np.ones(11),1-np.eye(11),rng.multinomial(11,[1/11]*11,20000)])
    den=b@N.T
    assert den.min()>0
    by=np.stack([np.einsum('aefk,rk,rf->rae',c.mean((3,4)),b,d,optimize=True)*100/den[:,None,:] for c in C])
    rates=by.mean(-1)
    O,L,D,B=rates
    assert O.min()>0
    diff=D-L
    gap=O-B
    center=(gap+diff)/2
    diameter=(gap-diff)/2
    overlap=O-L-D+B
    rel=100*diff/O
    kept=100*B/O
    tests={key:diff[:,i] for i,key in enumerate('WAVP')}
    for name,x in [('relative',rel),('kept',kept)]:
        for i,j in [(1,0),(1,2),(0,2)]:
            tests[name+'_'+'WAVP'[i]+'-'+'WAVP'[j]]=x[:,i]-x[:,j]
    y=np.stack(list(tests.values()),1)
    se=y[12:].std(0,ddof=1)
    crit=np.quantile(np.max(abs(y[12:]-y[0])/se,axis=1),.95)
    bounds={k:[float(a-b),float(a),float(a+b)] for k,a,b in zip(tests,y[0],crit*se)}
    det=(C.mean((3,4)).sum(-1)*100/N.sum(1)[None,None,:,None]).mean(2)
    return dict(rates=rates[:,0].tolist(),center=center[0].tolist(),diameter=diameter[0].tolist(),overlap=overlap[0].tolist(),kept=kept[0].tolist(),critical=crit,tests=bounds,region=by[:,0].tolist(),detector=det.tolist(),leave=[diff[1:12].min(0).tolist(),diff[1:12].max(0).tolist()])
if __name__=='__main__':
    with np.load(root/'counts.npz',allow_pickle=False)as data:
        print(json.dumps(summarize(data['C'],data['N']),indent=2))
