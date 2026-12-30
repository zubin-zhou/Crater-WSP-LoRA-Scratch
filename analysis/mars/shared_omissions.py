"""Appendix E.1, v57.6. Run python analysis/mars/shared_omissions.py [path/to/original.npz].

Default uses the aggregates below. The optional input (NumPy needed) is
analysis/mars/original.npz from the public analysis at commit
b4b3ac680ac902ffe1e7371bfb32f60c76b841d5. No images or network required.
Original DINOv3 strips, 96 tiles, reference matching, standard cap, 20 lists.
The only change is to the reference count in the eastern interior.
"""
import argparse
import hashlib
import math
from pathlib import Path

# Eligible catalog count, area (million km^2), matched counts summed over
# 20 lists for Mean WSP and Selected LoRA, respectively. Estimated diameters
# in [20,40) km, catalog sites in [10,40) km, original trimmed interiors.
EAST = (17, 0.2802959462571489, 104, 177)
WEST = (25, 0.3967311200839782, 86, 157)
SHA = "a52485d78c3b0329685698d8599c1b9e64e12e43cbc056fa572753b4fe6fcedb"


def aggregate(data, side):
    _, counts, _, areas = data["geo_" + side]
    hits = [data["g_" + side + "96" + route][2].reshape(20, 14)
            for route in ("W", "A")]
    return (int(counts.sum()), float(areas.sum()), *(int(x.sum()) for x in hits))


def check_file(path):
    import numpy as np
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Use the original.npz from the specified commit.")
    with np.load(path, allow_pickle=False) as data:
        for side, expected in (("east", EAST), ("west", WEST)):
            np.testing.assert_allclose(aggregate(data, side), expected, rtol=0, atol=1e-12)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, nargs="?")
    args = parser.parse_args()
    if args.npz:
        check_file(args.npz)
    # Each additional eligible eastern crater is missing from the catalog
    # and all three routes. Keep areas, predictions and matches fixed.
    ref = EAST[0] / EAST[1] - WEST[0] / WEST[1]
    wsp, lora = [(EAST[i] / EAST[1] - WEST[i] / WEST[1]) / 20 for i in (2, 3)]
    mid = (wsp + lora) / 2
    assert ref < 0 < wsp < lora
    first_positive = math.floor(-ref * EAST[1]) + 1
    first_closer = math.floor((mid - ref) * EAST[1]) + 1
    print("East minus west, craters per million km^2, fixed matches")
    print(f"Mean WSP {wsp:.8f}  Selected LoRA {lora:.8f}  midpoint {mid:.8f}")
    print("extra_east,reference,abs_error_WSP,abs_error_LoRA")
    for k in range(first_closer + 1):
        contrast = ref + k / EAST[1]
        ew, el = abs(wsp - contrast), abs(lora - contrast)
        print(f"{k},{contrast:.8f},{ew:.8f},{el:.8f}")
        assert (contrast > 0) == (k >= first_positive)
        assert (el < ew) == (k >= first_closer)
    assert (first_positive, first_closer) == (1, 4)
    print("These hypothetical thresholds do not estimate catalog omissions.")


if __name__ == "__main__":
    run()
