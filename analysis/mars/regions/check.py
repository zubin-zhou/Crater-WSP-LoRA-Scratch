"""Replay the north and south Mars comparisons after catalog matching."""
import hashlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("blocks.npz")
DATA_SHA = "91bbe5080cf5c398c132416a6e16c1c96c944860371477edd03d3fa6cee90ab8"
WEIGHTS_SHA = "c2800fb81a1ce4ba9c67aff2162d40300ac05f6e195b2a4643d09a323d1907a9"
OTHERS = [0, 2]  # Mean WSP, Scratch
NAMES = ["North", "South"]


def require(condition, name):
    if not np.all(condition):
        raise ValueError(name)


def printed(values, expected):
    np.testing.assert_array_equal(np.round(values, 2), expected)


def weights():
    rng = np.random.Generator(np.random.PCG64(373))
    draws, north, south = [rng.multinomial(n, [1/n] * n, 20000)
                           for n in (5, 11, 11)]
    raw = np.column_stack([draws, north, south]).astype("u1").tobytes()
    require(hashlib.sha256(raw).hexdigest() == WEIGHTS_SHA,
            "Resampling weights changed. Use NumPy 2.0.2.")
    return draws, north, south


def paired_recall(correct, totals, draw, blocks):
    # Two windows, four routes, five draws, eleven blocks. Splits and
    # detectors have already been averaged. Recompute each denominator.
    den = blocks @ totals.T
    require(den > 0, "Empty recall denominator")
    num = np.einsum("nd,nb,wrdb->nwr", draw, blocks, correct, optimize=True)
    rates = num / den[:, :, None] / draw.sum(axis=1)[:, None, None]
    return 100 * rates.mean(axis=1)


def gains(rates):
    return rates[..., 1:2] - rates[..., OTHERS]


def main():
    require(hashlib.sha256(DATA.read_bytes()).hexdigest() == DATA_SHA,
            "Input archive changed")
    with np.load(DATA, allow_pickle=False) as data:
        complete, large, area, occupied, cells, changes = (
            data[k] for k in ("complete", "large", "area", "occupied",
                              "counts", "transitions"))
    require(cells >= 0, "Invalid counts")
    require(cells[..., :3].sum(-1) == complete[None, :, :, None, None, None, None],
            "Incomplete site partition")
    recovered = (large[None, :, :, None, None, None, None] - cells[..., 3]
                 - cells[..., 4] + cells[..., 5] - cells[..., 6])
    require(recovered == cells[..., 7], "Density change decomposition")
    totals = complete.sum(-1)
    eligible = (large.sum(-1) >= 15) & (occupied >= 6)
    require(totals[1] >= 30, "Primary recall eligibility")
    require(totals[0, 0] == 21, "Row margin sensitivity")
    require(~eligible.reshape(2, 2, 2).all(-1), "Density eligibility changed")
    sample = np.column_stack([totals[1], large[1].sum(-1), occupied[1]])
    printed(sample, [[33, 4, 4], [514, 165, 22], [66, 10, 8], [822, 275, 22]])
    print("Table 33 | Complete, large, occupied rows (NV, NH, SV, SH)")
    print(sample)
    draw, north, south = weights()
    for j, block in enumerate((north, south)):
        pair = slice(2*j, 2*j+2)  # volcanic, highlands
        n = totals[1, pair]
        # Calculate the point estimates directly, independently of resampling.
        counts = cells[1, 1, pair]
        by_route = counts.sum(axis=-2).mean(axis=(2, 3, 4))
        rates = (100 * by_route[..., 2] / n[:, None]).mean(0)
        gain = gains(rates)
        correct = counts[..., 2].mean(axis=(3, 4))
        boot = paired_recall(correct, complete[1, pair], draw, block)
        require(np.isfinite(boot), "Invalid bootstrap replicate")
        # Four density contrasts fail eligibility. Keep all eight in the family.
        width = np.quantile(np.abs(gains(boot) - gain), 1-0.05/8,
                            axis=0, method="linear")
        limits = np.column_stack([gain, gain-width, gain+width])
        printed(rates, [[44.89, 50.57, 35.29, 69.22],
                        [35.93, 41.83, 23.16, 60.27]][j])
        printed(limits, [[[5.68, -2.97, 14.33], [15.28, 0.73, 29.84]],
                         [[5.90, -0.79, 12.58], [18.67, 4.64, 32.70]]][j])

        # In the same list, count LoRA correct vs comparator missed or
        # misclassified, then subtract the reverse transitions.
        joint = changes[pair]
        marg = counts[..., :3].sum(axis=(2, 3, 4, 5))
        require(joint.sum(-1) == marg[:, 1:2], "LoRA marginal")
        require(joint.sum(-2) == marg[:, OTHERS], "Comparator marginal")
        net = joint[:, :, 2, :2] - joint[:, :, :2, 2]
        parts = (100 * net / (20 * n[:, None, None])).mean(0)
        np.testing.assert_allclose(parts.sum(1), gain)
        printed(parts[1], [[14.83, 0.45], [19.27, -0.60]][j])

        # Contrast before taking absolute values. Areas in million km^2.
        a = area[1, pair].sum(1)
        ref = np.diff(large[1, pair].sum(1) / a)[0]
        delta = np.diff(by_route[..., 7] / a[:, None], axis=0)[0]
        gaps = np.r_[ref, delta]
        error = np.abs(delta - ref)
        g = error[1] - error[OTHERS]
        misses = np.diff(by_route[:, 1, 3] / a)[0]
        printed(gaps, [[71.17, 15.74, 26.01, 7.74, 42.75],
                       [127.01, 14.28, 22.69, 6.42, 47.12]][j])
        printed(g, [[-10.28, -18.28], [-8.41, -16.27]][j])
        printed([misses, ref-delta[1]], [[42.02, 45.16], [100.01, 104.32]][j])
        print(NAMES[j])
        print("  Table 7  | WSP, LoRA, Scratch, Full (base)", rates.round(2))
        for k, name in enumerate(("Mean WSP", "Scratch")):
            print("  Table 34 | vs %s  %+.2f [%+.2f, %+.2f] pp  G %+.2f (descriptive)"
                  % (name, *limits[k], g[k]))
        print("  Table 35 | Catalog then same four models", gaps.round(2))
        print("  Gain vs Scratch from misses and bin changes", parts[1].round(2))
        print("  LoRA density shortfall from misses / total  %.2f / %.2f"
              % (misses, ref-delta[1]))

        for fit in range(2):
            for trim in range(2):
                avg = cells[fit, trim, pair, ..., 2].sum(-1).mean((2, 3, 4))
                r = (avg / totals[trim, pair, None]).mean(0)
                require(np.argsort(r) == [2, 0, 1, 3], "Sensitivity ranking")
        detector = counts[..., 2].sum(-1).mean((2, 3)) / n[:, None, None]
        by_detector = 100 * (detector[:, 1] - detector[:, 0]).mean(0)
        printed(by_detector, [[8.60, 2.76], [8.60, 3.20]][j])
        by_draw = paired_recall(correct, complete[1, pair], 1-np.eye(5),
                                np.ones((5, 11)))
        by_block = paired_recall(correct, complete[1, pair], np.ones((11, 5)),
                                 1-np.eye(11))
        require(gains(np.vstack([by_draw, by_block])) > 0, "Leave-one-out direction")
        print("  LoRA vs WSP by detector (ring, voting)", by_detector.round(2))
    print("PASS  Table 7 (new pairs) and Tables 33-35. 20000 paired replicates.")


if __name__ == "__main__":
    main()
