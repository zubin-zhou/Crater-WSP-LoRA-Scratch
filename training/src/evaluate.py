from pathlib import Path
import json, os, sys, math, base64, zlib, time, hashlib, io, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
D = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def xyz(lat, lon):
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)


from functools import lru_cache


@lru_cache(None)
def bank(scale, radii):
    out = []
    for r in radii:
        h = math.ceil((r + 14) / 4)
        w = math.ceil((r + 14) / 4 / scale)
        dy, dx = np.ogrid[-h : h + 1, -w : w + 1]
        d = 4 * np.hypot(dy, dx * scale)

        def ring(z):
            v = np.exp(-((d - z) ** 2) / 8)
            return v / v.sum()

        out.append((r, (ring(r) - 0.5 * (ring(r - 6) + ring(r + 6))).astype("f")))
    return out


def suppress(z, r, cap):
    if len(z) == 0:
        return []
    # Stable descending order, with growing prefixes if needed.
    o = np.argsort(-z[:, 3], kind="stable")
    n = cap * 4
    while True:
        a = z[o[:n]]
        x = xyz(a[:, 0], a[:, 1])
        d = a[:, 2]
        tree = cKDTree(x)
        off = np.zeros(len(a), bool)
        kept = []
        for i in range(len(a)):
            if off[i]:
                continue
            kept.append(i)
            if len(kept) == cap:
                break
            j = np.array(tree.query_ball_point(x[i], 0.35 * d[i] / r))
            small = np.minimum(d[i], d[j])
            off[
                j[
                    (np.maximum(d[i], d[j]) <= 1.5 * small)
                    & (
                        np.linalg.norm(x[i] - x[j], axis=1)
                        <= 2 * np.sin(0.35 * small / (2 * r))
                    )
                ]
            ] = True
        if len(kept) == cap or n >= len(z):
            return a[kept].tolist()
        n *= 2


def detect(mask, L):
    p = L["p"]
    output = []
    for ids, y, x in L["paths"]:
        v = mask[ids].transpose(1, 0, 2).reshape(128, -1)
        if not v.any():
            continue
        im = cv2.resize(
            v.astype("f"), (v.shape[1] // 4, 32), interpolation=cv2.INTER_AREA
        )
        scale = math.cos(math.radians(y - 64 / p))
        for r, k in bank(scale, tuple(L["radii"])):
            s = cv2.filter2D(im, -1, k, borderType=cv2.BORDER_CONSTANT)
            if cv2.minMaxLoc(s)[1] < 0.05:
                continue
            j, i = np.nonzero((s >= 0.05) & (s == cv2.dilate(s, None)))
            if i.size:
                output.append(
                    np.column_stack(
                        [
                            y - (4 * j + 2) / p,
                            x + (4 * i + 2) / p,
                            np.full(len(i), 2 * r * L["step"]),
                            s[j, i],
                        ]
                    )
                )
    if not output:
        return []
    return suppress(np.vstack(output), L["r"], L["caps"][3])


def graph(cats, det, L, tol):
    v = xyz(*cats[:, :2].T)
    u = xyz(*det[:, :2].T)
    tab = cKDTree(u).sparse_distance_matrix(
        cKDTree(v), tol * max(cats[:, 2]) / L["r"], output_type="coo_matrix"
    )
    i, j = tab.row, tab.col
    dx = 2 * L["r"] * np.arcsin(tab.data / 2)
    ok = (dx <= tol * cats[j, 2]) & (abs(det[i, 2] - cats[j, 2]) <= tol * cats[j, 2])
    idx = np.lexsort((j, dx, i))
    idx = idx[ok[idx]]
    return i[idx], j[idx]


def assign(cats, z, L, tol=0.25):
    if not len(z):
        return np.zeros(len(cats), bool)
    det = np.asarray(z)
    i, j = graph(cats, det, L, tol)
    edges = [[] for _ in det]
    for a, b in zip(i, j):
        edges[a].append(b)
    owner = np.full(len(cats), -1)

    def augment(a, seen):
        for b in edges[a]:
            if b in seen:
                continue
            seen.add(b)
            if owner[b] < 0 or augment(owner[b], seen):
                owner[b] = a
                return True
        return False

    for a in np.unique(i):
        augment(a, set())
    mat = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(det), len(cats)))
    assert sum(maximum_bipartite_matching(mat, perm_type="column") >= 0) == sum(
        owner >= 0
    )
    return owner >= 0


def hough(m, L):
    p = L["p"]
    out = []
    for ids, y, x in L["paths"]:
        v = m[ids].transpose(1, 0, 2).reshape(128, -1)
        if not v.any():
            continue
        s = math.cos(math.radians(y - 64 / p))
        width = max(8, round(v.shape[1] * s / 4))
        img = cv2.resize(v * 255, (width, 32), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (5, 5), 0.8, borderType=cv2.BORDER_CONSTANT)
        edges = cv2.Canny(img, 30, 70, L2gradient=True)
        j, i = np.nonzero(edges)
        if not len(i):
            continue
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)[j, i]
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)[j, i]
        length = np.maximum(np.hypot(gx, gy), 1)
        dx = gx / length
        dy = gy / length
        for r in L["radii"]:
            a = r / 4
            ix = np.rint(np.concatenate([i + dx * a, i - dx * a])).astype(int)
            iy = np.rint(np.concatenate([j + dy * a, j - dy * a])).astype(int)
            ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < 32)
            u = (
                np.bincount(iy[ok] * width + ix[ok], minlength=width * 32)
                .reshape(32, width)
                .astype("f")
            )
            u = cv2.boxFilter(
                u, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            score = u / (2 * math.pi * a)
            peaks = cv2.GaussianBlur(u, (5, 5), 1, borderType=cv2.BORDER_CONSTANT)
            jj, ii = np.nonzero(
                (u >= 6) & (score >= 0.15) & (peaks == cv2.dilate(peaks, None))
            )
            if len(jj):
                out.append(
                    np.column_stack(
                        [
                            y - (4 * jj + 2) / p,
                            x + (ii + 0.5) * v.shape[1] / width / p,
                            np.full(len(jj), 2 * r * L["step"]),
                            peaks[jj, ii] / a,
                        ]
                    )
                )
    if not out:
        return []
    return suppress(np.vstack(out), L["r"], L["caps"][3])


def score(p, layout):
    seal = read(p / "seal.json")
    assert (
        sha(p / "masks.npz") == seal["masks"] and sha(p / "lock.json") == seal["lock"]
    )
    lock = read(p / "lock.json")
    fit = read(p / "fit.json")
    assert sha(p / "fit.json") == lock["fit"] and not set(fit["train"]) & set(
        lock["held"]
    )
    n = fit["name"]
    t = n.split("_")[0]
    L = layout["120" + t].copy()
    L["paths"] = [(np.array(ids), y, x) for ids, y, x in L["paths"]]
    keep = np.asarray(L["keep"], bool)
    cat = np.asarray(L["cat"])
    keys = fit["keys"]
    H = np.zeros((len(keys), len(lock["sizes"]), 2, 3, len(cat)), np.uint8)
    U = np.zeros(H.shape[:-1], np.int16)
    with np.load(p / "masks.npz") as z:
        assert set(z.files) == set(keys)
        for i, k in enumerate(keys):
            assert z[k].shape == (len(lock["sizes"]), len(keep), 128, 16)
            for j, y in enumerate(np.unpackbits(z[k], axis=-1)):
                y[~keep] = 0
                for a, fn in enumerate((detect, hough)):
                    q = fn(y, L)
                    for b, cap in enumerate(L["caps"][1:]):
                        H[i, j, a, b] = assign(cat, q[:cap], L)
                        U[i, j, a, b] = min(cap, len(q))
    assert (H.sum(-1) <= U).all() and (
        np.diff(H.sum(-1).astype(int), axis=-1) >= 0
    ).all()
    f = O / (n + ".npz")
    np.savez_compressed(f, h=H, u=U)

    print("order", keys, "caps", L["caps"][1:])
    for k, h in zip(keys, H):
        print(k, h.sum(-1).tolist(), 100 * h.mean())


if __name__ == "__main__":
    O = Path(sys.argv[1])
    score(O, {"120mola": read(Path(sys.argv[2]))})
