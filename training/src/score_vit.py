from evaluate import detect, hough, assign, sha, read
from pathlib import Path
import numpy as np, sys


def score(f, west):
    L = read(west)
    L["paths"] = [(np.array(ids), y, x) for ids, y, x in L["paths"]]
    cat = np.asarray(L["cat"])
    with np.load(f) as z:
        ms = np.unpackbits(z["west"], axis=-1)
    assert ms.shape == (1, 392, 128, 128) and len(cat) == 291
    h = np.zeros((1, 2, 3, len(cat)), bool)
    count = np.zeros((1, 2, 3), int)
    for j, fn in enumerate((detect, hough)):
        q = fn(ms[0], L)
        for k, cap in enumerate(L["caps"][1:]):
            h[0, j, k] = assign(cat, q[:cap], L)
            count[0, j, k] = min(cap, len(q))
    return h, count


if __name__ == "__main__":
    root, west = map(Path, sys.argv[1:])
    for arm in "WAV":
        p = root / arm
        assert sha(p / "maps.npz") == read(p / "seal.json")["maps"]
        assert sha(p / "lock.json") == read(p / "seal.json")["lock"]
        assert sha(p / "fit.json") == read(p / "lock.json")["fit"]
        h, n = score(p / "maps.npz", west)
        np.savez_compressed(p / "west.npz", h=h, count=n)
        print(arm, h.sum(axis=-1).tolist(), 100 * h.mean())
