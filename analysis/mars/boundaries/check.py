"""Recompute Appendix H from paired Mars block totals. Requires NumPy only."""
import hashlib
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

DATA = Path(__file__).with_name("counts.npz")
SHA256 = "891c67b90e8b18c0a3334a7fb75c90deed361562d59bb55e9df1800bc20f75d9"
NAMES = (
    "Row    / Row", "Across / Row", "Row    / Outer", "Across / Outer",
    "Fit change, outer", "Margin change, across", "Interaction",
    "Recall, row (pp)", "Recall, across (pp)",
)
# Printed values in Table 32 followed by the other five contrasts in Appendix H.
PAPER = [
    [-7.19, -16.05, 1.68], [-7.12, -15.95, 1.71],
    [-5.30, -9.08, -1.53], [-7.25, -10.90, -3.60],
    [-1.95, -4.07, 0.18], [-0.13, -7.33, 7.07], [-2.01, -4.06, 0.04],
    [6.92, 2.31, 11.54], [8.18, 3.16, 13.20],
]


def compute(data, draws, blocks, detector=None):
    # Rows are paired replicates. Each one shares its weights across all arms.
    weights = (draws[:, :, None] * blocks[:, None, :]).reshape(-1, 55).T

    def aggregate(key):
        # Combine splits and detectors before computing any absolute errors.
        counts = data[key].mean(axis=5)
        counts = counts.mean(axis=5) if detector is None else counts[..., detector, :]
        return counts.reshape(2, 2, 4, 2, 55) @ weights

    complete = data["complete"] @ blocks.T
    area = data["area"] @ blocks.T
    if np.any(complete <= 0) or np.any(area <= 0):
        raise ValueError("Invalid denominator in the fixed replay")
    recall = (100 * aggregate("correct") / complete[:, None]).mean(axis=3)
    catalog = data["large"] @ blocks.T / area
    density = aggregate("recovered") / area[:, None]
    target = catalog[:, 1] - catalog[:, 0]
    estimate = density[:, :, :, 1] - density[:, :, :, 0]
    error = abs(estimate - target[:, None])
    gap = error[:, :, 1] - error[:, :, 0]
    change = gap[1] - gap[0]
    leads = recall[:, 1, 1] - recall[:, 1, 0]
    contrasts = np.vstack((gap[0, 0], gap[1, 0], gap[0, 1], gap[1, 1],
                           change[1], gap[1, 1] - gap[1, 0],
                           change[1] - change[0], leads))
    return contrasts, recall, error, estimate, target


def check():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA256:
        raise ValueError("counts.npz checksum mismatch")
    with np.load(DATA, allow_pickle=False) as archive:
        data = dict(archive)
    equal = np.testing.assert_array_equal
    equal(data["complete"].sum(-1), [[42, 350], [67, 556]])
    equal(data["large"].sum(-1), [[11, 53], [24, 178]])
    equal(data["large"][1, 0, -1], 11)
    equal(np.round(data["area"].sum(-1), 2), [[0.76, 0.76], [2.26, 2.26]])
    equal(data["lengths"].shape, (2, 2, 40, 2))
    equal(data["lengths"].max(), 679)
    equal((data["lengths"] < 679).sum((1, 2, 3)), [4, 3])

    rng = np.random.default_rng(296)
    draws = np.vstack([np.full(5, 0.2), rng.multinomial(5, [0.2]*5, 20000)/5])
    blocks = np.vstack([np.ones(11), rng.multinomial(11, [1/11]*11, 20000)])
    values, recall, error, estimates, target = compute(data, draws, blocks)
    point, boot = values[:, 0], values[:, 1:]
    se = boot.std(axis=1, ddof=1)
    if not np.all(se > 0):
        raise ValueError("Degenerate bootstrap")
    maximum = np.max(abs((boot - point[:, None]) / se[:, None]), axis=0)
    radius = np.quantile(maximum, 0.95) * se
    results = np.column_stack((point, point - radius, point + radius))
    equal(np.round(results, 2), PAPER)
    equal(np.round(target[:, 0], 2), [55.37, 68.08])
    order = [3, 1, 0, 2]
    for ranking in (error[..., 0], -recall[..., 0]):
        equal(np.argsort(ranking), np.tile(order, (2, 2, 1)))
    outer = estimates[1, 1, order, 0]
    equal(np.round(outer, 2), [34.86, 20.56, 13.31, 8.75])
    for det, expected in enumerate([-2.25, -1.64]):
        result = compute(data, draws[:1], blocks[:1], det)[0]
        equal(np.round(result[4, 0], 2), expected)
    deleted = compute(data, np.full((11, 5), 0.2), 1 - np.eye(11))[0][4]
    equal(np.round([deleted.min(), deleted.max(), deleted[-1]], 2), [-2.21, -1.68, -2.15])

    print("Table 32 | Catalog B-A (row, outer): %.2f, %.2f" % tuple(target[:, 0]))
    print("Fit / Trim or contrast       Estimate    Simultaneous 95% interval")
    for label, (value, lo, hi) in zip(NAMES, results):
        print(f"{label:27s}  {value:7.2f}    [{lo:6.2f}, {hi:6.2f}]")
    print("Across / Outer B-A (base full, LoRA, Mean WSP, scratch):",
          ", ".join(f"{n:.2f}" for n in outer))
    print("PASS  Table 32 and Appendix H. Nine contrasts, 20000 paired replicates.")


if __name__ == "__main__":
    check()
