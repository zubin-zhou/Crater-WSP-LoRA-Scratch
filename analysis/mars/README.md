# Recompute the Mars comparisons

[Paper guide](../../docs/guide.md) · [v57 index](../index-v57.csv) · [Legacy tables](table-map.csv) · [Data sources](../../training/docs/data.md)

[Appendix I](regions/) checks two new pairs separately from the first pair (A and B). Run `python -B analysis/mars/regions/check.py` from the root for the lower panel of Table 7 and Tables 33–35. [Appendix H](boundaries/) checks boundary choices in A and B. The analyses below retain their original numbering.

The paired runs test whether LoRA adds recall when the starting weights are fixed. The regional test compares complete routes on new terrain. It includes donor selection and excludes the two generated programs.

## Run on a CPU

From the repository root, use Python 3.9–3.11 with assertions enabled.

```bash
python -m pip install -r analysis/mars/requirements.txt
python -B analysis/mars/replay.py
```

This takes no external data or GPU. A successful run reports 182 checks covering 465 scalar entries, including controls and intervals beyond the printed cells. The script replaces `replay.json` and `recomputed.json` in this directory. The root command with `--full` runs the same checks in temporary storage. Neither command runs inference or rematches craters.

## Which numbers should agree?

| Key | Estimate | Interpretation |
|---|---|---|
| `8/96X`, `8/96Y` | +4.19, +4.98 pp | LoRA gains over the frozen P1 and P2 starts at 96 tiles |
| `10/A-W_correct`, `10/A-V_correct` | +8.19, +22.20 pp | Selected LoRA gains over Mean WSP and scratch in correct-bin recall, weighting the two regions equally |
| `40/terms_W`, `40/terms_A` | 10.08, 14.15 | Absolute errors in the original east minus west density difference |
| `46/W`, `46/A` | 41.00, 33.82 | Absolute errors in the new B minus A density difference |

## Inputs by table

| Tables | Quantity and controls | Inputs |
|---|---|---|
| 8, 43 | Original Mars recall, program controls and paired adaptation | original.npz, pairs.csv |
| 42 | Correct-bin recall under strict matching, 24 pooled and 48 detector-specific contrasts in separate families | strict.npz |
| 44 | Correct-bin recall, mean absolute density error and east minus west density for large craters | original.npz |
| 10, 45, 46 | Original density difference and the two held-out regions, including interval eligibility | strict.npz, blocks.json, per_list.csv |

W is Mean WSP, H the screened frozen donor, A Selected LoRA, V training from scratch and P pretrained full fine-tuning. The region labels A and B in the paper are separate from the route codes. X and Y indicate programs P1 and P2, F frozen, L adapted. All gains are in percentage points except density outcomes, which are in matched catalog sites per million square kilometres. The intervals follow the individual analysis families. There is no correction across all tables.

### Reading replay.json

- 8 entries include two budget means and the paired LoRA effects. X and Y changes compare 96 with 12 tiles. 43 uses a two-budget average. The four tests for each program use Bonferroni percentile intervals. A P0 suffix inside the arrays means the original AP order. P1 to P5 in those array keys are the other score permutations, not the two generated programs. The MAG suffix refers to the mean update scaled to the program norm.
- 42 entries index region, tolerance (0 original, 1 strict), radius fit (0 grid, 1 narrow, 2 wide) and contrast (0 LoRA minus mean, 1 full minus LoRA). Separate detectors are ring contrast and edge voting in that order. Route indices in levels follow W, A, V, P. Interval triples give estimate, lower and upper limits.
- 44 rows report correct-bin percentage, average absolute density error and recovered east minus west. The twelve paired outcomes use 100,000 replicates. The original data use 14 latitude bands. Original and new surveys are never pooled.
- 10 route rows give recall in A, B, equal-region mean, and B minus A density. Original rows use W, A, V, P in order. The two density-error contrasts have only an estimate because region A had 11 eligible large sites, below 15. 45 gives all-site recall followed by correct, wrong and missed percentages among complete sites. 46 gives the two densities, signed error, misses and crossings. Per-list data have one row per survey and one per dominant-unit subset. Do not pool those 320 records as independent lists.

## Why the density comparison changes

For the three main routes, 40/terms reports the miss term, the net crossing term and their signed sum for the original strips. The arrays in regional.npz contain missed large sites, entries from below 20 km, downward crossings and exits at 40 km. Each array has axes event, list and latitude band. All 20 list counts in each strip must satisfy the same accounting identity by band. Compare the last three fields in the 46 rows for the new regions. Use the absolute value of the sum to compare the size of the error. Subtracting magnitudes of the individual terms would discard cancellation. These are descriptive checks, with no additional tests.

## Inputs and scope

The original.npz hit arrays have axes draw, split, detector, cap and latitude band. The g_ arrays contain correct, complete-hit, large and small counts by draw, split, detector and band. The geo_ arrays hold complete, large and small denominators and eligible area. The numbers 217, 283, 284 and 289 identify the baseline, first program, second program and paired runs. Keep original program scores separate from the paired frozen controls. One western 12-tile P2 event differs between runs. Both means round to 28.01%.

P1.txt and P2.txt contain the original submitted expressions. The brief files are archived Chinese task descriptions and anonymous fitting summaries. editor.py supplies the tensor interpreter. The replay checks donor-order invariance on a synthetic example and zero-input behavior. The program scores come from saved hit counts, not that example. The 40 pairs in pairs.csv contain run fingerprints and comparison flags. These check recorded equality, not the underlying model bytes.

preregister.md is the original internal Chinese protocol. The two seal files link its hash to the archived prediction inventory. Some referenced items are upstream identifiers and are not distributed here. The package checks the recorded chain and all 160 list summaries against the 11-block counts. It does not reconstruct an external timestamp, reselect regions, train models, regenerate candidates, recompute one-to-one assignments or independently verify catalog completeness. The expected.json file is an acceptance reference. Statistics are calculated from the retained arrays before comparison at absolute tolerance 1e-8.

## Credits and redistribution scope

The authors supply analysis code, numerical summaries, research instructions, checksums and two expressions generated with OpenAI GPT-6.2 Astra. The original Chinese protocol records the limits of the inference phase. Its dates are internal records. No external registration is implied.

- The image source was [USGS Viking MDIM 2.1](https://astrogeology.usgs.gov/search/map/viking_mdim2_1_grayscale_global_mosaic_232m). Regional screening used the [USGS geologic map of Mars, SIM 3292](https://pubs.usgs.gov/sim/3292/).
- Reference counts use the [Robbins and Hynek Mars crater database, corrected 2020 release](https://craters.sjrdesign.net/). The statistics describe recovery of cataloged sites. The catalog has known omissions and diameter uncertainties.
- We used [Meta DINOv3](https://github.com/facebookresearch/dinov3) under the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

This directory distributes no image pixels, map layers, individual catalog rows, model weights or upstream model implementations. Obtain those products from their providers under the applicable terms.

## Appendix Y

[Reproduce the additional row in Table 10 and Tables 51–52](donor-catalog/). Run `python -B analysis/mars/donor-catalog/check.py` from the root or use the full replay.
