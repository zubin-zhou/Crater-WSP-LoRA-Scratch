import io, csv, hashlib, json, struct, zipfile, sys, math
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import layout61


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RADIUS = R = 3396.0
PPD = PIX = layout61.grid["mola"][3]
STEP = RADIUS * np.pi / 180 / PPD
coord = np.array(layout61.geo("mola")["coord"])
LATS = np.unique(coord[:, 0]).tolist()
LONS = [np.unique(coord[:, 1]).tolist()]
N = len(coord)


def xyz(lat, lon):
    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


ARCH = "Catalog_Mars_Release_2020_1kmPlus_FullMorphData.csv"
COLUMNS = ["CRATER_ID", "LAT_CIRC_IMG", "LON_CIRC_IMG", "DIAM_CIRC_IMG"]


def catalogue(split):
    assert split in (0, 1)
    if split:
        lock = json.loads((DIR / "freeze.json").read_bytes())
        assert lock["sealed_validation_predictions"] and lock["allowed"] == [
            "local",
            "transfer",
            "extended",
        ]
        assert lock["data"] == sha(DIR / "training.json")
        assert all((sha(k) == v for (k, v) in lock["deps"].items()))
    v = json.loads((DIR / "catalogue.json").read_bytes())
    p = DIR / "rob2020.zip"
    assert v["sha"] == sha(p) and v["file"] == ARCH
    tables = []
    with zipfile.ZipFile(p) as f:
        q = f.getinfo(ARCH)
        assert q.file_size == v["expanded"] and q.CRC == v["crc"]
        with f.open(q) as fp:
            for rows in pd.read_csv(
                fp,
                usecols=COLUMNS,
                dtype={"CRATER_ID": "string"},
                encoding="utf-8-sig",
                chunksize=32768,
            ):
                lon = rows[COLUMNS[2]] % 360
                cond = lon.between(LONS[split][0] - 3, LONS[split][-1] + 4)
                a = rows.loc[cond, COLUMNS].copy()
                a[COLUMNS[2]] = lon.loc[cond]
                a = a[a[COLUMNS[1]].abs().le(44.0) & a[COLUMNS[3]].between(10.0, 80.0)]
                tables.append(a)
    b = pd.concat(tables, ignore_index=True)
    assert b.notna().all().all() and b.CRATER_ID.is_unique and (len(b) > 0)
    key = np.array(
        [
            int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big") % 2**52
            for s in b.CRATER_ID
        ]
    )
    assert len(np.unique(key)) == len(b)
    return np.column_stack([b[COLUMNS[1:]].to_numpy("d"), key])


def gen(coord, split, hw=0.88, diam="all"):
    assert set(coord[:, 1]) == set(LONS[split]) and set(coord[:, 0]) == set(LATS)
    assert hw in [0.88, 0.49, 1.47] and diam in ["all", "small", "large"]
    cr = catalogue(split)
    if diam != "all":
        cr = cr[cr[:, 2] < 20.0 if diam == "small" else cr[:, 2] >= 20.0]
    cc = xyz(cr[:, 0], cr[:, 1])
    centers = xyz(coord[:, 0] + 0.5, coord[:, 1] + 0.5)
    cand = cKDTree(cc).query_ball_point(centers, 85.0 / RADIUS)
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
        if i % 29 == 0:
            ref = (
                2.0
                * RADIUS
                * np.arcsin(
                    np.minimum(
                        1.0,
                        np.linalg.norm(point[::200, None] - cc[js][None], axis=2) / 2,
                    )
                )
            )
            assert np.max(np.abs(ref - dist[::200])) < 2e-05
        band = np.abs(dist - r) <= hw
        out[i] = band.any(1).reshape(128, 128)
        ids.append(cr[np.asarray(js)[band.any(0)], 3].astype("i8").tolist())
    return (out, ids)


def build(path):
    global DIR
    DIR = path
    return gen(coord, 0)[0]
