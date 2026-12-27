import io, csv, hashlib, json, struct, zipfile, sys, math
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import layout61


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RADIUS = R = 470.0
PPD = PIX = layout61.grid["ceres"][3]
STEP = RADIUS * np.pi / 180 / PPD
coord = np.array(layout61.geo("ceres")["coord"])
LATS = np.unique(coord[:, 0]).tolist()
LONS = [np.unique(coord[:, 1]).tolist()]
N = len(coord)


def xyz(lat, lon):
    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


N = 128
B = 20
M = 1200


def rc2deg(r, c):
    return (90.0 - (r + 0.5) / PIX, (c + 0.5) / PIX)


PINS = {"C": "a5a5de13540a609166ef3c7d0ae062fa656088f3019e853aa5f5527acfaf7d3e"}
CSVPATH = "ceres_dawn_fc2_craterdatabase_zeilnhofer_2020/pds4-like_prerelease/ZeilnhoferMichaelCeresCraterDatabase.csv"


def source(k):
    return next(DIR.glob("*.zip"))


def fields():
    assert sha(source("C")) == PINS["C"]
    with zipfile.ZipFile(source("C")) as z:

        def stream(s):
            keys = [k for k in z.namelist() if k.endswith(s)]
            assert len(keys) == 1
            return z.open(keys[0])

        shp = stream(".shp")
        a = shp.read(100)
        assert (
            struct.unpack_from("<I", a, 32)[0] == 1
            and struct.unpack_from(">I", a, 0)[0] == 9994
        )
        d = stream(".dbf")
        (n, l, s) = struct.unpack_from("<IHH", d.read(32), 4)
        assert (n, l, s) == (44594, 705, 2271)
        v = d.read(l - 32)
        assert [
            v[j * 32 : j * 32 + 11].split(b"\x00")[0].decode() for j in range(4)
        ] == ["Crater_ID", "Latitude__", "Longitude", "Dc__km_"]
        g = csv.reader(io.TextIOWrapper(z.open(CSVPATH), encoding="latin1", newline=""))
        assert next(g)[:6] == [
            "Latitude",
            "Longitude",
            "Crater_ID",
            "Dc_km",
            "Minor_Dc_km",
            "Pres",
        ]
        count = 0
        plus = 0
        inconsistent = 0
        invalid = 0
        other = 0
        records = []
        for x in g:
            if not any(x):
                continue
            count += 1
            y = d.read(s)
            b = shp.read(28)
            assert y[0] == 32 and struct.unpack_from(">II", b, 0) == (count, 10)
            (lon, lat) = (float(x[0]), float(x[1]))
            km = float(x[3])
            (t, xx, yy) = struct.unpack_from("<Idd", b, 8)
            assert t == 1 and -90 <= lat <= 90 and (0 <= lon <= 360)
            assert abs((lon - xx + 180) % 360 - 180) < 1e-07 and abs(lat - yy) < 1e-07
            assert (
                abs(lon - float(y[274:293])) < 1e-07
                and abs(lat - float(y[255:274])) < 1e-07
                and (abs(km - float(y[293:312])) < 1e-06)
            )
            if not -90 <= lon <= 90:
                invalid += 1
            key = y[1:255].strip().decode()
            if x[2] != key:
                if x[2] == key.replace("+", ""):
                    plus += 1
                else:
                    inconsistent += 1
            try:
                pres = float(x[5])
            except ValueError:
                pres = -1.0
                other += 1
            records.append((lat, lon, km, count, pres, x[2]))
        assert count == n and invalid > 0
        return (
            records,
            dict(
                records=count,
                wrong_lat_if_as_named=invalid,
                dbf_plus=plus,
                dbf_other=inconsistent,
                missing_pres=other,
                all_xy_verified=True,
            ),
        )


def west():
    (data, qa) = fields()
    subset = [v for v in data if 16.0 <= v[1] < 164.0 and 3 <= v[2] <= 20.0]
    selected = np.array([v[:5] for v in subset], "d")
    qa.update(
        shared_ids=len(subset) - len(set((v[-1] for v in subset))),
        repeated_geometry=len(subset) - len(set((v[:3] for v in subset))),
    )
    return (selected, qa)


def raster(c, rows, hw=0.26):
    assert c.shape[1] == 2 and rows.shape[1] == 5 and (0.14 < hw <= 0.42)
    (lat, lon) = rc2deg(c[:, 0] + 63.5, c[:, 1] + 63.5)
    bounds = xyz(lat, lon)
    centers = xyz(rows[:, 0], rows[:, 1])
    assert np.max(rows[:, 2]) <= 20.0
    cand = cKDTree(centers).query_ball_point(bounds, 24.0 / R)
    y = np.zeros((len(c), 128, 128), bool)
    hit = []
    for j, ((r, col), idx) in enumerate(zip(c, cand)):
        if not idx:
            hit.append([])
            continue
        (la, lo) = rc2deg(r + np.arange(128)[:, None], col + np.arange(128)[None])
        point = xyz(*[v.ravel() for v in np.broadcast_arrays(la, lo)])
        q = point @ centers[idx].T
        dist = R * np.arccos(np.clip(q, -1.0, 1.0))
        inside = np.abs(dist - 0.5 * rows[idx, 2]) <= hw
        y[j] = inside.any(1).reshape(128, 128)
        hit.append(rows[np.asarray(idx)[inside.any(0)], 3].astype(int).tolist())
    return (y, hit)


def build(path):
    global DIR
    DIR = path
    return raster(coord, west()[0])[0]
