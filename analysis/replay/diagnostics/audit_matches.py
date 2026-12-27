"""Site-level audit of two fixed candidate lists. See Sec. 6 and Appendices J-K.
Inputs use indices, without assumptions about the coordinate system. Python 3.9+.
"""
from collections import defaultdict
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment

def single(n, edges):
    """edges maps (reference, proposal) to 0 or 1. Keep all admissible edges.
    A 1 means an eligible site and a diameter in the correct group.
    Returns maximum hits on the full graph, least and most correct matches.
    """
    if not edges:
        return 0, 0, 0
    proposals = {p:j for j,p in enumerate(sorted({p for _,p in edges}))}
    W = np.zeros((n,len(proposals)), dtype=np.int64)
    bonus = n+1
    def best(sign):
        for (i,p),q in edges.items():
            if not 0 <= i < n or q not in (0,1):
                raise ValueError("invalid edge or score")
            W[i,proposals[p]] = bonus+sign*q
        vals = W[linear_sum_assignment(W, maximize=True)]
        h = int(np.count_nonzero(vals))
        return h, sign*(int(vals.sum())-h*bonus)
    h,lo = best(-1)
    g,hi = best(1)
    assert h == g and lo <= hi
    return h,lo,hi

def differences(base, alt):
    """Each input is the output of single. Return attainable endpoints for alt minus base."""
    return alt[1]-base[2], alt[2]-base[1]

def paired(n, eligible, base, alt):
    """Exact extrema of net recovery and net correction. Proposal IDs are local to each list.
    base/alt use the same edge convention as single. Reference IDs must align.
    Inspect component size before using on dense scenes. Runtime may be exponential.
    """
    ok = set(eligible)
    if not ok.issubset(range(n)):
        raise ValueError('Reference outside catalog')
    links = defaultdict(set)
    options = [defaultdict(list), defaultdict(list)]
    for k,E in enumerate((base,alt)):
        for (i,p),q in E.items():
            if not 0 <= i < n or q not in (0,1) or (i not in ok and q):
                raise ValueError('Invalid weighted edge')
            links[(k,p)].add(i)
            options[k][i].append((p,int(q)))
    def components():
        unused = set(range(n))
        while unused:
            todo = [unused.pop()]
            ids = []
            while todo:
                i = todo.pop()
                ids.append(i)
                for k in (0,1):
                    for p,_ in options[k][i]:
                        new = unused & links[(k,p)]
                        unused.difference_update(new)
                        todo.extend(new)
            yield ids
    def states(ids, k):
        # discard equivalent assignments only after checking full maximum cardinality
        arcs = {(j,p):q for j,i in enumerate(ids) for p,q in options[k][i]}
        target = single(len(ids),arcs)[0]
        results=set()
        def search(j,used,z):
            if len(used)+len(ids)-j < target:
                return
            if j == len(ids):
                if len(used)==target:
                    results.add(z)
                return
            i=ids[j]
            search(j+1,used,z+(0,))
            for p,q in options[k][i]:
                if p not in used:
                    search(j+1, used | {p}, z+((1+q) if i in ok else 0,))
        search(0,set(),())
        return results
    limits = np.zeros((4,2),int)
    for ids in components():
        if not (ok & set(ids)):
            continue
        v=[]
        for a,b in product(states(ids,0),states(ids,1)):
            recovery=sum((x==0 and y==2)-(x==2 and y==0) for x,y in zip(a,b))
            correction=sum((x==1 and y==2)-(x==2 and y==1) for x,y in zip(a,b))
            v.append([recovery+correction,recovery,correction,recovery-correction])
        limits[:,0]+=np.min(v,axis=0)
        limits[:,1]+=np.max(v,axis=0)
    assert tuple(limits[0]) == differences(single(n,base),single(n,alt))
    return dict(zip(('gain','recovery','correction','balance'),limits.tolist()))

def crossing_sites(diameters, complete, templates, cut, tol):
    """Return catalog indices above the cut that can be assigned below it by size.
    This is a necessary diameter condition only. No predictions enter it.
    """
    if len(diameters)!=len(complete) or cut<=0 or not 0<=tol<1:
        raise ValueError('invalid reference layout, cut or tolerance')
    below=[s for s in templates if 0<s<cut]
    if not below:return set()
    top=max(below)
    return {j for j,(d,ok)in enumerate(zip(diameters,complete)) if ok and d>=cut and top>=(1-tol)*d}

def eligible_edges(edges,selected):
    """Keep the full graph and score only the requested subset."""
    return {(i,p):int(i in selected and q==1)for (i,p),q in edges.items()}

def example():
    # Site 0 can be matched on either side of a size cut. Site 1 has a new match.
    # Incomplete site 2 competes with site 1. Losing it would reduce total matches.
    a={(0,0):1,(0,1):0,(2,2):0}
    b={(0,0):1,(1,1):1,(1,2):0,(2,2):0}
    return paired(3,{0,1},a,b)
if __name__=='__main__':
    print(example())
