"""Tables 10, 51 and 52. Run with Python 3 and NumPy. Rates in %, differences in percentage points."""
from pathlib import Path
import numpy as np
import json
root=Path(__file__).resolve().parent
def analyze(tag):
    assert tag in ('p0','p1')
    first=tag=='p0'
    labels='WAVPHF' if first else 'WAVPH'
    cats=['Robbins'] if first else ['Robbins','Liu_field','Liu_rim']
    with np.load(root/(tag+'.npz'),allow_pickle=False) as z:
        C,N,lens=z['C'],z['N'],z['lens']
    assert C.shape==(len(cats),2,len(labels),2,5,2,2,11)
    assert N.sum(-1).tolist()==[[42,350],[32,309],[34,309]][:len(cats)]
    assert np.all(C>=0) and np.all(C<=N[:,None,None,:,None,None,None,:])
    assert 0<lens.min()<=lens.max()<=679
    rng=np.random.default_rng(296)
    d=np.vstack([np.ones((12,5)),rng.multinomial(5,[.2]*5,20000)])/5
    b=np.vstack([np.ones(11),1-np.eye(11),rng.multinomial(11,[1/11]*11,20000)])
    reports={}; keys=[]; contrasts=[]
    for i,cat in enumerate(cats):
        den=b@N[i].T
        assert den.min()>0
        by=np.stack([np.einsum('aefk,rk,rf->rae',c.mean((3,4)),b,d,optimize=True)*100/den[:,None,:] for c in C[i]])
        rates=by.mean(-1)
        det=(C[i].mean((3,4)).sum(-1)*100/N[i].sum(1)[None,None,:,None]).mean(2)
        reports[cat]=dict(sites=N[i].sum(1).tolist(),mean=rates[:,0].tolist(),regional=by[:,0].tolist(),detector=det.tolist())
        if first or i:
            for rule,row in zip(['original','strict'],rates):
                for x,y in (['FA','FH'] if first else ['AW','AV']):
                    keys.append(cat+' '+rule+' '+x+'-'+y)
                    contrasts.append(row[:,labels.index(x)]-row[:,labels.index(y)])
    y=np.stack(contrasts,axis=1)
    se=y[12:].std(0,ddof=1)
    cv=np.quantile((abs(y[12:]-y[0])/se).max(1),.95)
    ci=np.stack((y[0],y[0]-cv*se,y[0]+cv*se,y[1:12].min(0),y[1:12].max(0)),1)
    return dict(routes=labels,mean_length=lens.mean((2,3,4)).tolist(),min_length=lens.min((2,3,4)).tolist(),
                catalogs=reports,critical=float(cv),contrasts=dict(zip(keys,ci.tolist())))
if __name__=='__main__':
    print(json.dumps({k:analyze(k) for k in ('p0','p1')},indent=2))
