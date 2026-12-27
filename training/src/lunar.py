import io, csv, hashlib, json, struct, zipfile, sys, math
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import layout61


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RADIUS = R = 1737.4
PPD = PIX = layout61.grid["lunar"][3]
STEP = RADIUS * np.pi / 180 / PPD
coord = np.array(layout61.geo("lunar")["coord"])
LATS = np.unique(coord[:, 0]).tolist()
LONS = [np.unique(coord[:, 1]).tolist()]
N = len(coord)


def xyz(lat, lon):
    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


def catalogue(split, clean=False):
    assert split in [0, 1]
    if split == 1:
        assert (DIR / "freeze.json").is_file() and json.loads(
            (DIR / "freeze.json").read_bytes()
        )["sealed_validation_predictions"]
    tables = []
    for k, (n, cols) in enumerate(
        [
            ("LROCCraters.csv", ["Lat", "Long", "Diameter (km)"]),
            ("HeadCraters.csv", ["Lat", "Lon", "Diam_km"]),
        ]
    ):
        a = pd.read_csv(DIR / n)
        (lat, lon, d) = a[cols].to_numpy(dtype="d").T
        ok = (
            (d >= 5.0)
            & (d <= 40.0)
            & (lon >= LONS[split][0] - 3)
            & (lon <= LONS[split][-1] + 4)
            & (np.abs(lat) < 50)
        )
        if k == 0 and clean:
            ok &= a["tag"].to_numpy() == "standard"
        key = k * 100000 + np.arange(len(a))
        tables.append(np.stack([lat[ok], lon[ok], d[ok], key[ok]], 1))
    b = np.vstack(tables)
    assert len(np.unique(b[:, 3])) == len(b)
    return b


def gen(coord, split, clean=False, hw=0.45):
    assert set(coord[:, 1]) == set(LONS[split])
    cr = catalogue(split, clean=clean)
    cc = xyz(cr[:, 0], cr[:, 1])
    centers = xyz(coord[:, 0] + 0.5, coord[:, 1] + 0.5)
    cand = cKDTree(cc).query_ball_point(centers, 43.0 / RADIUS)
    out = np.zeros((len(coord), 128, 128), np.int8)
    ids = []
    dx = (np.arange(PPD) + 0.5) / PPD
    for i, ((lat, lon), js) in enumerate(zip(coord, cand)):
        if not js:
            ids.append([])
            continue
        (yy, xx) = np.meshgrid(lat + 1 - dx, lon + dx, indexing="ij")
        point = xyz(yy.ravel(), xx.ravel())
        r = cr[js, 2] / 2.0
        dist = RADIUS * np.arccos(np.clip(point @ cc[js].T, -1.0, 1.0))
        band = np.abs(dist - r) <= hw
        out[i] = band.any(1).reshape(128, 128)
        ids.append(cr[np.asarray(js)[band.any(0)], 3].astype(int).tolist())
    return (out, ids)


def build(path):
    global DIR
    DIR = path
    return gen(coord, 0)[0]
