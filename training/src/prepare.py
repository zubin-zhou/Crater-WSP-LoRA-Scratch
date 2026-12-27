import numpy as np, json, sys, math
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy import ndimage as ndi
from types import SimpleNamespace
from PIL import Image
import layout61, importlib

PIX = 60
DATA = {
    # bytes, image offset, ETag, target instrument, angular resolution, radius m
    "mola": (
        4247470869,
        738069,
        "240d78787b434f0dfba602faa5763d8d-507",
        "mola",
        256.0,
        3396190.0,
    ),
    "lunar": (
        5959263751,
        874303,
        "47d026c2618ee60e92eda4f2e0e5347b-711",
        "lunar",
        1737400 * np.pi / 18000,
        1737400.0,
    ),
    "mercury": (
        4247470901,
        738101,
        "a4cd0c5c563f0580176483c08a97af3b-507",
        "mercury",
        256.0,
        2439400.0,
    ),
    "loi": (
        4247471083,
        738283,
        "7156f92a0e45a617ea2929573405cf55-507",
        "mercury",
        256.0,
        2439400.0,
    ),
}

GEO = {}
for t in ["lunar", "mercury", "mola"]:
    geo0 = layout61.geo(t)
    c = np.array(geo0["coord"])
    GEO[t] = SimpleNamespace(
        PPD=layout61.grid[t][3],
        LATS=np.unique(c[:, 0]).tolist(),
        LONS=[np.unique(c[:, 1]).tolist()],
    )


def geom(k):
    (n, offset, tag, f, res, radius) = DATA[k]
    (w, h) = (109164, 54582) if k == "lunar" else (92160, 46080)
    deg = 2 if f == "mercury" else 1
    assert offset + w * h == n and GEO[f].PPD * deg == 128
    return (f, w, h, deg, res)


def geo(k, lat):
    (f, w, h, deg, res) = geom(k)
    assert lat in GEO[f].LATS
    r0 = int(np.floor((90 - lat - deg) * res + 1e-07))
    r1 = int(np.ceil((90 - lat) * res - 1e-07))
    if k == "mola":
        r1 += 1
    cols = []
    for row in GEO[f].LONS:
        west = (row[0] + 180) % 360
        east = west + len(row) * deg
        assert 0 < west < east < 360 and 180 + row[-1] + deg == east + (
            360 if row[0] > 180 else 0
        )
        lo = int(np.floor(west * res + 1e-07))
        hi = int(np.ceil(east * res - 1e-07))
        if k == "mola":
            hi += 1
        assert 0 < lo < hi <= w
        cols.append([lo, hi])
    return (r0, r1, cols)


def proj(n, width, lo, step):
    edges = lo + np.arange(n + 1) * step
    assert edges.min() >= -1e-07 and edges.max() <= width + 1e-07
    edges = np.where(np.abs(edges - np.rint(edges)) < 1e-07, np.rint(edges), edges)
    j = np.arange(n)[:, None]
    x = edges[:-1, None]
    y = edges[1:, None]
    q = np.floor(x).astype(int) + np.arange(6)[None]
    w = np.minimum(y, q + 1) - np.maximum(x, q)
    keep = w > 0
    assert q[keep].min() >= 0 and q[keep].max() < width
    mat = csr_matrix(
        (w[keep] / step, ((j + np.zeros_like(q))[keep], q[keep])), shape=(n, width)
    )
    np.testing.assert_allclose(mat @ np.ones(width), 1.0, rtol=1e-09, atol=1e-09)
    b = np.floor(edges)
    q = b * b * 0.5 + (edges - b) * (b + 0.5)
    np.testing.assert_allclose(
        mat @ (np.arange(width) + 0.5), np.diff(q) / step, rtol=1e-08, atol=1e-07
    )
    return mat


def rectify(k, lat, side, x, mode):
    (f, w, h, deg, res) = geom(k)
    g = GEO[f]
    n = len(g.LONS[side])
    (r, s, cols) = geo(k, lat)
    (a, b) = cols[side]
    assert x.shape == (s - r, b - a)
    west = (180 + g.LONS[side][0]) % 360
    oy = int(mode in ("south", "both"))
    ox = int(mode in ("east", "both"))
    scale = res / g.PPD
    L = proj(128, len(x), (90 - lat - deg) * res - r + oy, scale)
    T = proj(n * 128, x.shape[1], west * res - a + ox, scale)
    valid = x > 0

    def ag(v):
        return (T @ (L @ v).T).T

    numer = ag(x)
    denom = ag(valid.astype("d"))
    if k != "lunar":
        div = int(scale)

        def direct(v):
            return (
                v[oy : oy + 128 * div, ox : ox + 128 * n * div]
                .reshape(128, div, 128 * n, div)
                .mean((1, 3))
            )

        np.testing.assert_allclose(direct(x), numer, atol=1e-09)
        np.testing.assert_allclose(direct(valid), denom, atol=1e-09)
    else:
        for i in [0, 7, 63, 94, 127]:
            for j in np.linspace(0, 128 * n - 1, 7).astype(int):
                y0 = (90 - lat - deg + i / 128) * res - r
                x0 = (west + j / 128) * res - a
                value = 0.0
                coverage = 0.0
                for j0 in range(int(x0), int(np.ceil(x0 + scale))):
                    for i0 in range(int(y0), int(np.ceil(y0 + scale))):
                        u = (
                            (min(i0 + 1, y0 + scale) - max(y0, i0))
                            * (min(j0 + 1, x0 + scale) - max(x0, j0))
                            / scale**2
                        )
                        value += u * x[i0, j0]
                        coverage += u * valid[i0, j0]
                assert (
                    abs(numer[i, j] - value) < 1e-06
                    and abs(denom[i, j] - coverage) < 1e-08
                )
    y = numer / np.where(denom > 1e-12, denom, 1.0)
    y[denom <= 1e-12] = np.nan
    assert np.nanmin(y) > 0.0 and np.nanmax(y) <= 255.0001
    out = y.reshape(128, n, 128).transpose(1, 0, 2).astype("f")
    return (
        out,
        dict(
            zero=int((~valid).sum()),
            missing=int(np.isnan(out).sum()),
            partial=int(((denom < 0.999999) & (denom > 0)).sum()),
            source=x.size,
            min=float(np.nanmin(y)),
            max=float(np.nanmax(y)),
            coverage=float(denom.mean()),
        ),
    )


def rc2deg(r, c):
    return (90.0 - (r + 0.5) / PIX, (c + 0.5) / PIX)


def remap(p, row, col):
    (lat, lon) = rc2deg(row, col)
    iy = (738290.0 - np.deg2rad(lat) * 470000.0) / 140.0 - 0.5
    ix = (np.deg2rad(lon - 180.0) * 470000.0 + 1476510.0) / 140.0 - 0.5
    assert (
        iy.min() > 0
        and iy.max() + 1 < len(p)
        and (ix.min() > 0)
        and (ix.max() + 1 < p.shape[1])
    )
    (y, x) = np.broadcast_arrays(iy[:, None], ix[None])
    out = ndi.map_coordinates(
        p,
        [y, x],
        output=np.float64,
        order=1,
        mode="constant",
        cval=-1.0,
        prefilter=False,
    )
    y = (row + 0.5) * 136.7174581 / 140.0 + (738290.0 - 738274.27374) / 140.0 - 0.5
    x = (col + 0.5) * 136.7174581 / 140.0 + (1476510.0 - 1476548.54748) / 140.0 - 0.5
    y = y[:, None]
    x = x[None]
    i = y.astype(int)
    j = x.astype(int)
    a = y - i
    b = x - j
    other = (1 - a) * ((1 - b) * p[i, j] + b * p[i, j + 1]) + a * (
        (1 - b) * p[i + 1, j] + b * p[i + 1, j + 1]
    )
    diff = float(np.max(abs(other - out)))
    assert diff < 0.005, diff
    assert out.min() >= -1e-10 and out.max() <= 255.0 + 1e-10
    return (out, diff)


def tiles(t, root):
    g = layout61.geo(t)
    if t == "ceres":
        Image.MAX_IMAGE_PIXELS = 250000000
        p = np.asarray(Image.open(root / "Ceres_HAMO_mosaic_global.tif"))
        assert p.shape == (10546, 21093)
        return np.concatenate(
            [
                remap(p, i + np.arange(128), c + np.arange(60 * 128))[0]
                .reshape(128, 60, 128)
                .transpose(1, 0, 2)
                for i, c in g["coord"][::60]
            ]
        ).astype("f")
    d = root / "optical84" / t / "raw"
    rows = json.loads((d / "receipt.json").read_bytes())["rows"]
    blocks = []
    for lat in GEO[t].LATS:
        chunks = []
        for r in rows:
            if r["job"][1] == lat:
                with np.load(d / ("%s_%s.npz" % tuple(r["job"][1:3]))) as part:
                    chunks.append(part["side0"])
        blocks.append(rectify(t, lat, 0, np.vstack(chunks), "base")[0])
    a = np.concatenate(blocks)
    a[np.isnan(a)] = a[np.isfinite(a)].mean(dtype="d")
    return a


def prepare(root, out):
    out.mkdir(exist_ok=True)
    for t in ["lunar", "mercury", "ceres", "mola"]:
        g = layout61.geo(t)
        ids = np.array(g["fit"])[layout61.draws(t, 0)]
        product = (
            root
            / {
                "lunar": "moon",
                "mercury": "mercury",
                "ceres": "ceres63/product",
                "mola": "mola",
            }[t]
        )
        img = tiles(t, product if t == "ceres" else root)
        raw = np.ascontiguousarray(img[ids])
        u = np.stack([raw, np.zeros_like(raw)], 1).astype("d")
        mu = u.mean((0, 2, 3))[0]
        sd = u.std((0, 2, 3))[0]
        x = np.zeros((len(ids), 2, 128, 128), "f")
        x[:, 0] = (u[:, 0] - mu) / sd
        y = importlib.import_module(t).build(product)[ids].astype("u1")
        np.savez_compressed(out / (t + ".npz"), x=x, y=y, raw=raw, mu=mu, sd=sd)
        if t == "mola":
            np.save(out / "query.npy", img[g["query"]])
        print(t, raw.shape, y.sum(), flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
