"""Check the same-donor contrasts without regenerating assignments."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def check(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        return sum(check(actual[k], value) for k, value in expected.items())
    if isinstance(expected, str):
        assert actual == expected
        return 0
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
    assert np.shape(actual) == np.shape(expected)
    return np.size(expected)


def replay(folder):
    output = subprocess.check_output([sys.executable, "-B", str(folder / "replay.py")])
    result = json.loads(output)
    n = check(result, json.loads((folder / "results.json").read_bytes()))
    return result, n


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable assertions.")
    for key, digest in json.loads((ROOT / "manifest.json").read_bytes()).items():
        assert hashlib.sha256((ROOT / key).read_bytes()).hexdigest() == digest, key
    with np.load(ROOT / "counts.npz") as data, np.load(ROOT.parent / "tolerance/counts.npz") as old:
        np.testing.assert_array_equal(data["N"], old["N"])
        np.testing.assert_array_equal(data["C"][:, [0, 2]], old["C"][[0, 3], :2])
    result, n = replay(ROOT)
    delta = np.array(result["contrasts"])[:, 0].reshape(2, 2)
    bounds = json.loads((ROOT / "audit.json").read_bytes())
    assert np.all(bounds["min"] <= delta + 1e-8)
    assert np.all(bounds["max"] >= delta - 1e-8)
    print("H-M and A-H (pp), original then strict", np.round(result["contrasts"], 2))
    print(f"PASS  Table 50, {n} numeric entries")
