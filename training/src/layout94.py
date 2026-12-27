"""Immutable pairing. No import of a target map, label or evaluation."""

import hashlib, itertools

bodies = ("lunar", "mola", "mercury", "ceres")
targets = bodies + tuple("b" + str(j) for j in range(7))
sizes = {"A": 32, "C": 192}


def key(*args):
    return hashlib.sha256(
        "|".join(map(str, ["experiment94", *args])).encode()
    ).hexdigest()


def ordered(a, *salt):
    return sorted(a, key=lambda k: key(*salt, k))


def order(study, pack):
    # All 192 images, new 32 excludes the original first 32.
    second = ordered(range(32, 192), "subset", study, pack)[:32]
    rest = ordered([i for i in range(192) if i not in second], "rest", study, pack)
    assert not set(second) & set(range(32)) and sorted(second + rest) == list(
        range(192)
    )
    return second + rest


def sources(t):
    return [u for u in bodies if u != ("mola" if t.startswith("b") else t)]


def schedule():
    groups = {}
    for t, a, j, v, k in itertools.product(targets, "RU", range(5), "HP", "AC"):
        n = t + "_" + a + str(j) + v + k
        old = 62 if t.startswith("b") else 61
        pack = (t[1:] + "_" if old == 62 else t) + str(j)
        arms = ["V", "A", "T"] + [m + s for s in sources(t) for m in "LXDF"]
        assert len(set(arms)) == 15
        groups[n] = dict(
            target=t,
            study=old,
            pack=pack,
            arch=a,
            draw=j,
            product=v,
            label=k,
            seed=94001 + j,
            steps=256,
            arms=ordered(arms, n, "arms"),
            perm=order(old, pack),
        )
    assert len(groups) == 440
    return {k: groups[k] for k in ordered(groups, "queue")}


def op(code, v):
    assert v in "HP" and code[0] in "VATLXDF"
    return ("P" if v == "H" else "H") if code[0] == "X" else v
