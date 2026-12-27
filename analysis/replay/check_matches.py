"""Cross-check component solutions against exhaustive whole-graph solutions on small inputs."""
import runpy
from pathlib import Path
from itertools import product
from random import Random
import json
ref=runpy.run_path(str(Path(__file__).with_name('audit_matches.py')))
if not __debug__:raise RuntimeError('do not turn off assertions')
def brute(n,eligible,E):
    nmax=-1
    out=set()
    for seq in product(*[[None]+[k for j,k in E if i==j]for i in range(n)]):
        used=[p for p in seq if p is not None]
        if len(set(used))!=len(used) or len(used)<nmax:continue
        if len(used)>nmax:
            out.clear()
            nmax=len(used)
        out.add(tuple(-1 if i not in eligible else (0 if p is None else int(E[i,p])+1)for i,p in enumerate(seq)))
    return nmax,out
def span(z):return [min(z),max(z)]
rng=Random(235)
def trial(n):
    elig={i for i in range(n) if rng.random()<.74}
    groups=[];edges=[]
    for k in range(2):
        m=rng.randrange(6)
        density=rng.choice([0,.25,.5,.7,1])
        e={(i,j):int(i in elig and rng.random()<.55) for i in range(n)for j in range(m)if rng.random()<density}
        h,S=brute(n,elig,e)
        assert list(ref['single'](n,e))==[h]+span([x.count(2)for x in S])
        groups.append(S);edges.append(e)
    result=ref['paired'](n,elig,*edges)
    gains=[];corrected=[]
    for l,r in product(*groups):
        gains.append(r.count(2)-l.count(2))
        corrected.append(sum(y-x for x,y in zip(l,r) if x>=1 and y>=1))
    assert result['gain']==span(gains)
    assert result['correction']==span(corrected)
    assert result['recovery']==span([x-y for x,y in zip(gains,corrected)])
    assert result['balance']==span([x-2*y for x,y in zip(gains,corrected)])
for j in range(480):trial(j%6)
print(json.dumps({'passed':480,'seed':235,'example':ref['example']()}))
