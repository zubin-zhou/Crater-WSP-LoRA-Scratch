"""Check the two post hoc analyses without regenerating assignments."""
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
    with np.load(ROOT / "counts.npz") as data, np.load(ROOT / "strict/counts.npz") as strict:
        np.testing.assert_array_equal(data["N"], strict["N"])
        np.testing.assert_array_equal(data["C"][3], strict["C"])
    joint, n = replay(ROOT / "strict")
    factorial, m = replay(ROOT)
    check(factorial["rates"][3], joint["mean"])
    np.testing.assert_allclose(np.subtract(factorial["rates"][0], joint["mean"]),
                               np.add(factorial["center"], factorial["diameter"]),
                               rtol=0, atol=1e-8)
    low, high = np.array(json.loads((ROOT / "bounds.json").read_bytes())["bounds"])
    assert np.all(low <= np.array(factorial["rates"]) + 1e-8)
    assert np.all(high >= np.array(factorial["rates"]) - 1e-8)
    print("Strict recall (%) in W, A, V, P order", np.round(joint["mean"], 2))
    print("Minimum center minus diameter loss (pp)", np.round(low[2] - high[1], 2))
    print(f"PASS  Tables 47-49, {n + m} numeric entries")
