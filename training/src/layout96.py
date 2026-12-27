"""Matched source priors: only unscored manifests are needed."""

import layout94
from layout94 import bodies, targets, order, sources, sizes
import hashlib


def key(*args):
    return hashlib.sha256(
        "|".join(map(str, ["experiment96", *args])).encode()
    ).hexdigest()


def schedule():
    groups = {}
    for n, g in layout94.schedule().items():
        if g["label"] != "A":
            continue
        arms = (
            ["T", "V"]
            + [
                method + p + d
                for p in "TV"
                for d in sources(g["target"])
                for method in "BLK"
            ]
            + [method + p for p in "TV" for method in "WGE"]
        )
        assert len(arms) == 26 and len(set(arms)) == 26
        groups[n] = dict(
            g, arms=sorted(arms, key=lambda k: key(n, k)), seed=96001 + g["draw"]
        )
    assert len(groups) == 220
    return {n: groups[n] for n in sorted(groups, key=lambda k: key("queue", k))}


def reference(g, t):
    assert t in sources(g["target"])
    return t + "_" + g["arch"] + str(g["draw"]) + g["product"] + "C"


def branch(g, arm):
    assert arm in g["arms"]
    if arm in ("T", "V"):
        return arm, arm, []
    k = arm[0]
    prior = arm[1]
    m = arm[2:]
    if k in "WGE":
        assert m == ""
        return k, prior, sources(g["target"])
    assert m in sources(g["target"]) and k in "BLK"
    return k, prior, [m]


def protocol():
    return dict(groups=schedule(), supply="study94", n=5720)
