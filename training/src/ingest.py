"""Verify user-provided files and extract the registered strips locally."""

import json, sys, hashlib, io, zipfile, os, tempfile
from pathlib import Path
import numpy as np

spec = json.loads(Path(__file__).with_name("sources.json").read_bytes())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checked(path, expected, generate):
    if path.exists():
        if digest(path.read_bytes()) != expected:
            raise ValueError("Unexpected existing file " + str(path))
        return
    data = generate()
    if digest(data) != expected:
        raise ValueError("Source mismatch " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def local_bytes(body, interval):
    start, end = interval
    with (root / "mosaics" / spec["mosaics"][body].split("/")[-1]).open("rb") as f:
        f.seek(start)
        return f.read(end - start)


def tile(r):
    body, lat, i, j = r["job"]
    d = root / "optical84" / body / "raw"

    def make():
        b = local_bytes(body, r["range"])
        a = np.frombuffer(b, "u1").reshape(j - i, -1)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for k, (x, y) in enumerate(r["cols"]):
                entry = zipfile.ZipInfo(f"side{k}.npy")
                entry.create_system = 3
                with archive.open(entry, "w", force_zip64=True) as stream:
                    np.lib.format.write_array(
                        stream, np.ascontiguousarray(a[:, x:y]), allow_pickle=False
                    )
        return buf.getvalue()

    checked(d / f"{lat}_{i}.npz", r["sha"], make)


def record(p, obj):
    if p.exists():
        if json.loads(p.read_bytes()) != obj:
            raise ValueError(str(p))
    else:
        p.write_text(json.dumps(obj))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    missing = [
        str(root / k)
        for k in list(spec["files"])
        + [
            "mosaics/" + v.split("/")[-1]
            for b, v in spec["mosaics"].items()
            if not all(
                (
                    root
                    / "optical84"
                    / b
                    / "raw"
                    / ("%s_%s.npz" % tuple(r["job"][1:3]))
                ).is_file()
                for r in spec["tiles"][b]
            )
        ]
        if not (root / k).is_file()
    ]
    if missing:
        raise SystemExit(
            "Provide these files first (see README):\n" + "\n".join(missing)
        )
    for k, (_, h) in spec["files"].items():
        if digest((root / k).read_bytes()) != h:
            raise ValueError("Wrong file: " + k)
    for body, rows in spec["tiles"].items():
        for r in rows:
            tile(r)
        record(root / "optical84" / body / "raw" / "receipt.json", dict(rows=rows))
        print(body, len(rows), "verified")
    record(root / "mola/catalogue.json", spec["mars"])
