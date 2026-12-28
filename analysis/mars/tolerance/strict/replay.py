from pathlib import Path
import numpy as np, json
root=Path(__file__).resolve().parent
def summarize(C,N):
    assert C.shape==(4,2,5,2,2,11) and N.shape==(2,11)
    assert N.sum(-1).tolist()==[42,350]
    rng=np.random.default_rng(296)
    d=np.vstack([np.ones((12,5)),rng.multinomial(5,[.2]*5,20000)])/5
    b=np.vstack([np.ones(11),1-np.eye(11),rng.multinomial(11,[1/11]*11,20000)])
    den=b@N.T
    assert den.min()>0
    by=np.einsum('aefk,rk,rf->rae',C.mean((3,4)),b,d,optimize=True)*100/den[:,None,:]
    means=by.mean(2)
    pairs=[(1,0),(1,2),(0,2),(3,1),(3,0),(3,2)]
    y=np.stack([means[:,i]-means[:,j] for i,j in pairs],1)
    se=y[12:].std(0,ddof=1)
    crit=np.quantile(np.max(abs(y[12:]-y[0])/se,axis=1),.95)
    det=(C.mean((2,3)).sum(-1)*100/N.sum(1)[None,:,None]).mean(1)
    res={}
    for k,(i,j) in enumerate(pairs):
        v=y[0,k]; h=crit*se[k]
        res['WAVP'[i]+'-'+'WAVP'[j]]=dict(pp=v,ci=[v-h,v+h],leave=[min(y[1:12,k]),max(y[1:12,k])],det=(det[i]-det[j]).tolist())
    return dict(order='WAVP',regions=by[0].tolist(),mean=means[0].tolist(),critical=crit,contrasts=res)
if __name__=='__main__':
    data=np.load(root/'counts.npz',allow_pickle=False)
    report=summarize(data['C'],data['N'])
    print(json.dumps(report,indent=2))
