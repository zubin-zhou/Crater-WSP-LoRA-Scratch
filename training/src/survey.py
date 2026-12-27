from pathlib import Path
import sys, json, numpy as np, math
from layout61 import geo, grid
import mola

T = ["lunar", "mola", "mercury", "ceres"]


def layout(t):
    (_, _, r, p, mx, w) = grid[t]
    mn = dict(zip(T, [5, 10, 40, 3]))[t]
    step = np.pi * r / (180 * p)
    a = geo(t)
    ij = np.array(a["coord"])[a["query"]]
    keep = np.ones(len(ij), bool)
    band = np.repeat(np.arange(a["strips"]), a["size"])
    if t == "ceres":
        (y, x) = (90.0 - ij[:, 0] / p, ij[:, 1] / p)
    else:
        (y, x) = (ij[:, 0] + 128.0 / p, ij[:, 1].astype(float))
    paths = []
    for a in sorted(set(y[keep])):
        ids = np.flatnonzero(keep & (y == a))
        ids = ids[np.argsort(x[ids])]
        for ii in np.split(ids, np.flatnonzero(np.diff(x[ids]) * p > 128.01) + 1):
            assert np.allclose(np.diff(x[ii]) * p, 128) and len(set(band[ii])) == 1
            paths.append((ii, a, x[ii[0]]))
    area = float(
        (np.sin(np.deg2rad(y[keep])) - np.sin(np.deg2rad(y[keep] - 128 / p))).sum()
        * np.deg2rad(128 / p)
        * r
        * r
    )
    caps = [max(1, round(area / (128 * step) ** 2 * k)) for k in [0.25, 0.5, 1.0, 2.0]]
    radii = np.linspace(
        mn / (2 * step), mx / (2 * step), math.ceil((mx - mn) / (6 * step)) + 1
    )
    return dict(
        t=t,
        r=r,
        p=p,
        step=step,
        w=w,
        y=y,
        x=x,
        band=band,
        keep=keep,
        paths=paths,
        caps=caps,
        area=area,
        radii=radii,
    )


def inside(lat, lon, L):
    ids = np.flatnonzero(L["keep"])
    dx = (np.asarray(lon)[:, None] - L["x"][ids] + 180) % 360 - 180
    dy = L["y"][ids] - np.asarray(lat)[:, None]
    (i, j) = np.nonzero(
        (dx >= 0) & (dx < 128 / L["p"]) & (dy >= 0) & (dy < 128 / L["p"])
    )
    assert len(set(i)) == len(i)
    return (i, L["band"][ids[j]])


def west(root):
    mola.DIR = Path(root) / "mola"
    rows = mola.catalogue(0)
    g = layout("mola")
    ids, bands = inside(*rows[:, :2].T, g)
    return dict(
        p=g["p"],
        r=g["r"],
        step=g["step"],
        caps=g["caps"],
        radii=g["radii"].tolist(),
        keep=g["keep"].tolist(),
        paths=[[idx.tolist(), float(y), float(x)] for idx, y, x in g["paths"]],
        cat=np.column_stack([rows[ids, :4], bands]).tolist(),
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(west(sys.argv[1])))
