from pathlib import Path
import numpy as np, json
root=Path(__file__).resolve().parent
def summarize(C,N):
    assert C.shape==(2,3,2,5,2,2,11) and N.sum(1).tolist()==[42,350]
    rng=np.random.default_rng(296)
    d=np.vstack([np.ones((12,5)),rng.multinomial(5,[.2]*5,20000)])/5
    b=np.vstack([np.ones(11),1-np.eye(11),rng.multinomial(11,[1/11]*11,20000)])
    den=b@N.T
    assert den.min()>0
    by=np.stack([np.einsum('aefk,rk,rf->rae',c.mean((3,4)),b,d,optimize=True)*100/den[:,None,:] for c in C])
    rates=by.mean(-1)
    y=np.concatenate([np.diff(row,axis=1)for row in rates],axis=1)
    se=y[12:].std(0,ddof=1)
    cv=np.quantile((abs(y[12:]-y[0])/se).max(1),.95)
    ci=np.stack((y[0],y[0]-cv*se,y[0]+cv*se),1)
    det=(C.mean((3,4)).sum(-1)*100/N.sum(1)[None,None,:,None]).mean(2)
    return dict(routes="WHA",means=rates[:,0].tolist(),regional=by[:,0].tolist(),det=det.tolist(),contrasts=ci.tolist(),critical=float(cv),leave=np.stack([y[1:12].min(0),y[1:12].max(0)]).tolist())
if __name__=='__main__':
    data=np.load(root/'counts.npz',allow_pickle=False)
    print(json.dumps(summarize(data['C'],data['N']),indent=2))
