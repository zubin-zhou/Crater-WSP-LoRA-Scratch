import io, csv, hashlib, json, struct, zipfile, sys, math
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import layout61


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RADIUS = R = 2439.4
PPD = PIX = layout61.grid["mercury"][3]
STEP = RADIUS * np.pi / 180 / PPD
coord = np.array(layout61.geo("mercury")["coord"])
LATS = np.unique(coord[:, 0]).tolist()
LONS = [np.unique(coord[:, 1]).tolist()]
N = len(coord)


def xyz(lat, lon):
    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


CATDIG = "9cee8c25e689c2cb1e9da4802a510856b46bb0a34b56adb58b35e22b569d6dc0"


def rings(side):
    assert side in [0, 1]
    if side:
        s = json.loads((DIR / "freeze.json").read_bytes())
        assert (
            s["complete"]
            and s["data"] == sha(DIR / "training.json")
            and (s["predeclared"] == sha("mercury_plan.md"))
        )
        assert all((sha(n) == v for (n, v) in s["deps"].items()))
    p = DIR / "catalogue.txt"
    assert sha(p) == CATDIG
    a = pd.read_csv(p, sep="\t", usecols=["FID", "x_coord", "y_coord", "Diameter_km"])
    u = a["x_coord"] % 360
    sub = a.loc[
        u.between(LONS[side][0] - 5, LONS[side][-1] + 7) & a["y_coord"].abs().le(52.0)
    ].copy()
    sub["x_coord"] = sub["x_coord"] % 360
    assert (
        sub.FID.is_unique
        and (not sub.isna().any().any())
        and (sub.Diameter_km.min() > 0)
    )
    cr = sub.loc[
        sub.Diameter_km.between(40.0, 112.0),
        ["y_coord", "x_coord", "Diameter_km", "FID"],
    ].to_numpy("d")
    assert len(cr) > 0 and np.equal(cr[:, 3], cr[:, 3].astype("i8")).all()
    return cr


def generate(coord, side, width=1.265, size="all", offset=0):
    assert (
        set(coord[:, 0]) == set(LATS)
        and set(coord[:, 1]) == set(LONS[side])
        and (len(coord) == N)
    )
    assert width in (1.265, 0.7, 2.1) and size in ("all", "small", "large")
    assert offset == 0 or (side == 0 and offset in [-2, -1, 1, 2])
    cr = rings(side)
    if size == "small":
        cr = cr[cr[:, 2] < 64.0]
    if size == "large":
        cr = cr[cr[:, 2] >= 64.0]
    cr[:, 1] += offset
    centers = xyz(coord[:, 0] + 1, coord[:, 1] + 1)
    cc = xyz(cr[:, 0], cr[:, 1])
    cand = cKDTree(cc).query_ball_point(centers, 120.0 / RADIUS)
    answer = np.zeros((N, 128, 128), "i1")
    ids = []
    step = (np.arange(128) + 0.5) / 64
    for i, ((lat, lon), js) in enumerate(zip(coord, cand)):
        if not js:
            ids.append([])
            continue
        (yy, xx) = np.meshgrid(lat + 2 - step, lon + step, indexing="ij")
        points = xyz(yy.flatten(), xx.flatten())
        dist = RADIUS * np.arccos(np.clip(points @ cc[js].T, -1.0, 1.0))
        if i % 17 == 0:
            v = np.linalg.norm(points[::113, None] - cc[js][None], axis=2)
            ref = 2 * RADIUS * np.arcsin(v / 2)
            assert abs(ref - dist[::113]).max() < 2e-05
        mask = abs(dist - cr[js, 2][None] / 2) <= width
        answer[i] = mask.any(1).reshape(128, 128)
        ids.append(cr[js, 3][mask.any(0)].astype("i8").tolist())
    return (answer, ids)


def build(path):
    global DIR
    DIR = path
    return generate(coord, 0)[0]
