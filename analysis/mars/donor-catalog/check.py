"""Recompute the new Mars results from integer counts. Run with assertions enabled."""
import hashlib
import json
from pathlib import Path

import numpy as np

from replay import analyze
from verify import verify

root = Path(__file__).resolve().parent


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, str):
        assert actual == expected
    else:
        assert np.shape(actual) == np.shape(expected)
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions.")
    for name, digest in json.loads((root / "manifest.json").read_bytes()).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit("Digest mismatch for " + name)
    with np.load(root / "p0.npz") as full, np.load(root / "p1.npz") as cross:
        np.testing.assert_array_equal(full["C"][0, :, :5], cross["C"][0])
        np.testing.assert_array_equal(full["N"][0], cross["N"][0])
        np.testing.assert_array_equal(full["lens"][:5], cross["lens"])
        with np.load(root.parent / "same-donor/counts.npz") as frozen:
            np.testing.assert_array_equal(full["C"][0][:, [0, 4, 1]], frozen["C"])
            np.testing.assert_array_equal(full["N"][0], frozen["N"])
        with np.load(root.parent / "tolerance/counts.npz") as rules:
            np.testing.assert_array_equal(full["C"][0, :, :4], rules["C"][[0, 3]])

    expected = json.loads((root / "results.json").read_bytes())
    for tag in ("p0", "p1"):
        result = analyze(tag)
        compare(result, expected[tag])
        audit = verify(tag)
        assert audit["max_abs_error"] < 1e-9
        if tag == "p0":
            ref = result["catalogs"]["Robbins"]
            row = ref["regional"][0][5] + [rule[5] for rule in ref["mean"]]
            print("Table 10 | Donor full fit | A, B, mean, strict mean (%)")
            print(" ".join(f"{v:.2f}" for v in row))
            print("Table 51 | Gain and simultaneous 95% interval (pp)")
        else:
            print("Table 52 | Mean WSP, Selected LoRA, scratch (%)")
            for catalog in ("Liu_field", "Liu_rim"):
                for rule, values in zip(("original", "strict"), result["catalogs"][catalog]["mean"]):
                    print(catalog, rule, " ".join(f"{v:.2f}" for v in values[:3]))
            print("Gain and simultaneous 95% interval (pp)")
        for key, (point, lo, hi, *_) in result["contrasts"].items():
            print(f"{key} {point:.2f} [{lo:.2f}, {hi:.2f}]")
    print("PASS  Tables 10 (donor full fit), 51 and 52")


if __name__ == "__main__":
    main()
