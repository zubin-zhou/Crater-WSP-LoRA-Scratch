import zipfile, io


def arrays(file):
    result = {}
    with zipfile.ZipFile(file) as archive:
        for name in archive.namelist():
            b = archive.read(name)
            stream = io.BytesIO(b)
            assert np.lib.format.read_magic(stream) == (1, 0)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            assert not dtype.hasobject
            result[name[:-4]] = np.frombuffer(
                b, dtype=dtype, offset=stream.tell()
            ).reshape(shape, order="F" if fortran else "C")
    return result


import numpy as np, json, sys, hashlib
from pathlib import Path

d = Path(sys.argv[1])


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


a = {}
for k in ["mola", "lunar", "mercury", "ceres"]:
    f = arrays(d / (k + ".npz"))
    a[k] = {v: sha(f[v]) for v in ["y", "raw", "mu", "sd"]}
    a[k]["gray"] = sha(f["x"][:, 0])
a["query"] = sha(np.load(d / "query.npy"))
reference = json.loads(Path(__file__).with_name("input_hashes.json").read_text())
if a != reference:
    print("Different input fields:", [k for k in a if a[k] != reference[k]])
    raise SystemExit(1)
print("Exact match: all four inputs, masks, normalization and query pixels.")
