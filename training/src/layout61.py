"""A crossed observation experiment. All identifiers and splits are defined without scores."""

import hashlib, math, itertools as it

seed = 2026122161
bodies = ("lunar", "mola", "mercury", "ceres")
pair = dict(lunar="mercury", mercury="lunar", mola="ceres", ceres="mola")
product = dict(lunar="moon", mola="mola", mercury="mercury", ceres="ceres63")
grid = dict(
    lunar=(16, 108, 1737.4, 128, 40.0, 0.45),
    mola=(14, 72, 3396.0, 128, 80.0, 0.88),
    mercury=(24, 72, 2439.4, 64, 112.0, 1.265),
    ceres=(20, 60, 470.0, 60, 20.0, 0.26),
)
limit = {"A": 32, "C": 192}


def geo(t):
    n, c, r, p, d, w = grid[t]
    if t == "ceres":
        lat = [
            5400 - 60 * j - 64 for j in list(range(3, 49, 5)) + list(range(-3, -49, -5))
        ]
        lon = [1560 + 128 * j for j in range(c)]
        north = max(abs(90.0 - (u - 1) / 60.0) for u in lat)
    else:
        top = (
            range(3, 48, 4)
            if t == "mercury"
            else range(3, 46 if t == "lunar" else 40, 6)
        )
        lat = sorted([j - (t == "mercury") for j in top] + [-j - 1 for j in top])
        lon = [
            int(dict(lunar=-174, mola=6, mercury=12)[t] + 128 * j / p) for j in range(c)
        ]
        north = max(max(abs(u - 1 / p), abs(u + 129 / p)) for u in lat)
    assert len(lat) == n
    k = 2 * c // 5
    coords = [[la, lo] for la in lat for lo in lon]
    learn = [j * c + i for j in range(n) for i in range(k)]
    query = [j * c + i for j in range(n) for i in range(c - k, c)]
    da = ((c - 2 * k) * 128 - 2) / p
    assert 0 < da < 180 and max(lon) - min(lon) < (180 * 60 if t == "ceres" else 180)
    minimum = (
        2
        * r
        * math.asin(math.cos(math.radians(north)) * math.sin(math.radians(da) / 2))
    )
    assert minimum > d + 2 * w and len(learn) % 8 == 0 and not set(learn) & set(query)
    return dict(
        strips=n,
        columns=c,
        size=k,
        coord=coords,
        fit=learn,
        query=query,
        distance=minimum,
        diameter=d + 2 * w,
    )


def keyed(*tags):
    return hashlib.sha256("|".join(map(str, ("a61", seed, *tags))).encode()).hexdigest()


def unit(t, a, i):
    return f"{t}_{a}{i}"


def weights(i):
    return 612001 + i


def draws(t, i):
    # One deterministic uniform permutation per body and draw, independent of pixels.
    return sorted(range(len(geo(t)["fit"])), key=lambda j: keyed("support", t, i, j))[
        :192
    ]
