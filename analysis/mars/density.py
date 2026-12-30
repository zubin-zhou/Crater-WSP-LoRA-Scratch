"""Post hoc density diagnostics for Section 6 and Appendices E and I."""
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PINS = {
    "original.npz": "a52485d78c3b0329685698d8599c1b9e64e12e43cbc056fa572753b4fe6fcedb",
    "regional.npz": "fdb940a6e25b4c3bc96c5a2fbd8105993e2ceecfb6236ff3c9b4467f31e338e2",
    "regions/blocks.npz": "91bbe5080cf5c398c132416a6e16c1c96c944860371477edd03d3fa6cee90ab8"
}
ROUTES = ("Mean WSP", "Selected LoRA", "Scratch")


def load(name):
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError(f"Unexpected input: {name}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def window(n, area, missed, flux, recovered):
    """Columns are geographic blocks. Average counts over 20 lists."""
    np.testing.assert_array_equal(n - missed + flux, recovered)
    return np.vstack([n, area, missed.mean(0), flux.mean(0), recovered.mean(0)])


def strips():
    geo, terms = load("original.npz"), load("regional.npz")
    for code in "WAV":
        pair = []
        for side in ("east", "west"):
            _, n, _, area = geo["geo_" + side]
            missed, up, down, exits = terms[side + "_" + code].astype(float)
            rec = geo["g_" + side + "96" + code][2].reshape(20, 14)
            pair.append(window(n, area, missed, up - down - exits, rec))
        yield pair


def regions(data, start):
    for route in range(3):
        pair = []
        for j in (start, start + 1):  # volcanic, highland
            counts = data["counts"][1, 1, j, route].astype(float).reshape(20, 11, 8)
            missed, down, up, exits, rec = counts.transpose(2, 0, 1)[3:8]
            pair.append(window(data["large"][1, j], data["area"][1, j],
                               missed, up - down - exits, rec))
        yield pair


def decompose(pair, omit=None):
    # First minus second: east minus west, or highland shortfall (V minus H error).
    stats = []
    for blocks in pair:
        if omit is not None:
            blocks = np.delete(blocks, omit, axis=1)
        n, area, missed, flux, rec = blocks.sum(axis=1)
        stats.append([n / area, missed / n, flux / area, rec / area])
    first, second = np.array(stats)
    rho, f, x, recovered = first - second
    mean_rho, mean_f = (first + second)[:2] / 2
    terms = np.array([-mean_f * rho, -mean_rho * f, x])
    np.testing.assert_allclose(terms.sum(), recovered - rho, atol=1e-9)
    return np.r_[terms, rho, recovered, first[1], second[1]]


def check(values, expected):
    np.testing.assert_allclose(values, expected, rtol=0, atol=0.005)


def compare(rows):
    errors = np.abs(rows[:, :3].cumsum(axis=1)[:, 1:])
    return errors[1] - errors[0]


def main():
    pairs = list(strips())
    rows = np.array([decompose(p) for p in pairs])
    check(rows[1, :3], [1.28, 10.70, 2.18])
    check(compare(rows), [-0.26, 4.07])
    print("East minus west: mean, rate gap, crossings, signed error")
    for name, row in zip(ROUTES, rows):
        print(name, np.round(row[:3], 2), round(row[:3].sum(), 2))
        if not row[3] < 0 < min(row[4], row[4] - row[2]):
            raise ValueError("Unexpected regional order")
    print("LoRA minus Mean WSP absolute error (catalog, estimated):",
          np.round(compare(rows), 2))
    print("Omitted band (1-based), catalog contrast, two error differences")
    results = []
    for i in range(14):
        subset = np.array([decompose(p, i) for p in pairs])
        if i == 3:
            check(subset[:2, 4], [-1.22, -1.42])
        results.append([subset[0, 3], *compare(subset)])
        print(i + 1, *np.round(results[-1], 4))
    totals = (np.array(results) > 0).sum(axis=0)
    np.testing.assert_array_equal(totals, [6, 6, 13])
    print("Catalog flips and LoRA larger errors:", totals)

    data = load("regions/blocks.npz")
    for start, label in [(0, "North"), (2, "South")]:
        rows = np.array([decompose(p) for p in regions(data, start)])
        print(label, "H-V shortfall: mean, rate gap, crossings, total, miss rates V/H")
        for name, row in zip(ROUTES, rows):
            print(name, np.round(row[:3], 2), round(row[:3].sum(), 2),
                  np.round(row[5:], 5))
        check([rows[1, :2].sum(), rows[1, :3].sum()],
              [42.02, 45.16] if start == 0 else [100.01, 104.32])
    gaps = 100 * (rows[:2, 6] - rows[:2, 5])
    check(gaps, [40.55, 50.82])
    np.testing.assert_array_less(rows[1, 5:], rows[0, 5:])
    delta = rows[1, :3] - rows[0, :3]
    check([*delta, delta.sum()], [-15.71, 7.01, 0.29, -8.41])
    print("South H-V miss gaps (pp):", np.round(gaps, 2))
    print("South LoRA minus Mean WSP:", np.round(delta, 2), round(delta.sum(), 2))
    print("PASS  Post hoc density checks")


if __name__ == "__main__":
    main()
