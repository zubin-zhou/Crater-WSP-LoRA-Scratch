"""Exercise the actual evaluation kernels with a generated rim."""

import sys
import platform
from importlib import metadata
from pathlib import Path

print("Python", platform.python_version(), platform.system())
for name in ("numpy", "scipy", "pandas", "pillow", "opencv-python-headless"):
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        sys.exit("Install requirements.txt in this environment first.")
import numpy as np
import prepare, survey, ingest, lunar, mercury, mola, ceres
from evaluate import assign, detect, hough

if sys.argv[1] == "doctor":
    files = ingest.spec
    assert len(files["files"]) == 6 and sum(map(len, files["tiles"].values())) == 304
    print(
        "PASS: preprocessing and scoring imports. GPU and data are checked separately."
    )
else:
    y, x = np.indices((128, 128))
    mask = (abs(np.hypot(x - 65.5, y - 65.5) - 24) < 2.5).astype("u1")[None]
    grid = dict(
        r=3396.0,
        p=128,
        step=3396 * np.pi / (180 * 128),
        paths=[(np.array([0]), 0.5, 0.0)],
        caps=[89, 178, 357, 714],
        radii=[24.0],
    )
    cats = np.array(
        [[0.5 - 66 / 128, 66 / 128, 48 * grid["step"]], [5.0, 5.0, 48 * grid["step"]]]
    )
    for fn in (detect, hough):
        q = fn(mask, grid)
        print(fn.__name__, len(q))
        assert len(q) > 0 and assign(cats, q, grid).tolist() == [True, False]
        assert len(fn(np.zeros_like(mask), grid)) == 0
    assert assign(np.vstack([cats[0], cats[0]]), cats[:1], grid).sum() == 1
    print(
        "PASS: synthetic rim, empty tile and one-to-one matching. No paper scores computed."
    )
