# Do latitude boundaries change the ranking?

Appendix H, Table 32 (v56.17, page 22) tests whether two decisions change the result on held-out Mars terrain. **Fit** controls whether a detector can see the neighboring latitude rows. **Trim** controls which catalog sites enter the count after matching.

## Run on CPU

Use Python 3.9–3.12 and NumPy 2.0.2. From the directory containing this file, run

```sh
python -m pip install numpy==2.0.2
python -B check.py
```

From the full repository root, use `python -B analysis/mars/boundaries/check.py` or install the root requirements and run `python ai4ps.py replay --full`. No GPU, network access after installation, or external data are needed. The standalone check ends with

```text
PASS  Table 32 and Appendix H. Nine contrasts, 20000 paired replicates.
```

## Read the comparison

The density contrast is region B minus A in craters per million square kilometers. G subtracts the absolute error of Mean WSP from that of Selected LoRA. Negative G favors LoRA. With only the outer margin, G changes from −5.30 to −7.25 when fitting across rows. The change of −1.95 has a simultaneous 95% interval of [−4.07, 0.18]. The data leave open whether crossing row boundaries increases the advantage.

The four models retain their point ranking under all four treatments. The original row margins leave 11 eligible large craters in A, below the minimum of 15. Comparisons involving those margins and the four-way ranking are descriptive. This post hoc analysis supplements the primary comparison.

## What the file contains

`counts.npz` holds grouped totals from the original Mars catalog and the same 40 frozen model outputs. Each fit used the two original detectors. Across-row fits used available adjacent rows as context and retained candidate centers in the target row. After suppression and a cap of 679 per list, each full list was matched one to one at 25% tolerance before trimming. Short lists were kept. The arc fits in Appendix G are separate.

| Array | Dimensions in order | Meaning |
|---|---|---|
| `correct` | fit, trim, model, region, draw, split, detector, block | Complete catalog sites matched in the correct diameter bin at 20 km |
| `recovered` | same | Eligible sites matched to estimates in [20, 40) km |
| `complete` | trim, region, block | Catalog sites with complete rims for recall |
| `large` | same | Eligible catalog sites in [20, 40) km |
| `area` | same | Eligible area in millions of square kilometers |
| `lengths` | fit, region, model run, detector | Number of circles before matching, used only for cap and short-list checks |

Fit order is Row, Across. Trim order is Row, Outer. Models are Mean WSP, Selected LoRA, scratch and full tuning from the base. Regions are A, B. Each model has five draws and two splits. Detectors are ring contrast and edge voting. The 11 paired two-degree blocks run north to south from 3°S to 25°S. For density, eligible sites have catalog diameters in [10, 40) km and centers at least 20 km inside the specified boundary.

## Statistical replay

Average over splits and detectors, then pool blocks and draws before computing absolute errors. Recall averages the two regional rates equally. Resample five draws and 11 blocks independently with replacement, using identical weights for all comparisons (NumPy seed 296). Recompute denominators in each of 20,000 replicates. All are valid. Multiply each bootstrap standard error by the 95th percentile of the maximum absolute standardized deviation from the point estimates across the nine contrasts.

The first four rows report G. The next three compare fits at the outer margin, compare margins for across-row fits, and subtract the row-margin fit change from the outer-margin fit change. The last two rows give LoRA minus Mean WSP in correct-bin recall, in percentage points, under outer trimming. The script also checks the two detectors separately and omits each paired block in turn.

The replay starts after matching. It does not refit circles, repeat matching, verify list identities or estimate craters missing from both predictions and catalog. No imagery, catalog coordinates, weights or raw candidate lists are included.
