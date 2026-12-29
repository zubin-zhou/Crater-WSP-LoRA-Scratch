# Does the correct-bin recall gain carry over to new Mars regions?

Selected LoRA beat training from scratch in both pairs. Its lead over Mean WSP remained uncertain. Too few large craters qualified in either volcanic window to compare density errors with confidence.

## Run the statistical replay

From the repository root with Python and NumPy 2.0.2, run

```bash
python -B analysis/mars/regions/check.py
```

With the standalone files, run `python -B check.py` beside `blocks.npz`. The check runs on CPU without imagery, network access, SciPy or weights. The last line should read

```text
PASS  Table 7 (new pairs) and Tables 33-35. 20000 paired replicates.
```

The script recomputes the lower panel of Table 7, the counts and eligibility in Table 33, the eight comparisons in Table 34 and the catalog and matched contrasts in Table 35. It checks net transitions, detector effects, changes in fitting and trimming, and leave-one-out directions. Geographic labels, catalog matches, area integrals and counts of occupied rows are inputs. This replay starts after matching. It cannot reproduce training, circle fitting, image screening, the seal or the match assignment.

## What was fixed before scoring?

The two new pairs were registered internally after the first regional study (A and B). They share the Viking imagery product, corrected Robbins catalog and training draws. Only the new windows enter this replay. We used DINOv3 with 96 training and eight calibration tiles. Full fine-tuning starts from the pretrained base and serves as a descriptive control. The same-donor controls belong to A and B.

| Window | Longitude east | Latitude | Leading map unit | Tiles | List cap |
|---|---|---|---|---:|---:|
| NV | 249–281° | 3–25°N | AHv (81.6%) | 704 | 679 |
| NH | 326–358° | 3–25°N | mNh (45.9%) | 704 | 679 |
| SV | 252–282° | 6–28°S | lHv (58.6%) | 660 | 627 |
| SH | 182–212° | 6–28°S | mNh (48.7%) | 660 | 627 |

V denotes volcanic terrain and H highlands. Each whole window includes its northern and western edges. Both the center distance and absolute diameter error must be at most 25% of catalog diameter. We matched full lists before trimming. The primary procedure fits across neighboring latitude rows and trims only the perimeter. Row-by-row fitting and trimming are separate sensitivity checks.

* **Correct-bin recall.** A complete rim has its center at least half a catalog diameter from the boundary. Include misses in the denominator (10–80 km). A match counts if both diameters fall on the same side of 20 km, with 20 in the large bin. Each window needs at least 30 complete craters. Average the rates over lists, then weight both windows equally.
* **Density.** Inset by 20 km. Within catalog sites in [10, 40) km, count matches with estimates in [20, 40) km. Use highlands minus volcanic terrain per million square kilometers. Take the absolute difference from the catalog contrast after averaging. Each window needs at least 15 catalog craters in [20, 40) km across at least six rows. NV and SV have four and ten. All four density comparisons are descriptive.
* **Intervals.** Two pairs, two comparators and two endpoints give eight two-sided comparisons. Resample five training draws jointly across all windows and eleven two-row blocks jointly within each pair, independently between pairs. Retain splits and detectors. The code checks the generated weights against the registered weights by digest. With density ineligible, the prespecified Bonferroni rule retains all eight comparisons. The half-width is the 99.375th percentile of absolute deviations from the point estimate. Intervals crossing zero leave the direction unresolved.

## Inspect the grouped data

Open `blocks.npz` with `numpy.load(..., allow_pickle=False)`. All indices start at zero. The windows follow the table above. Blocks run north to south. The two trim choices are row margins and outer margins. The two fit choices are row by row and across rows.

| Key | Axes | Contents |
|---|---|---|
| `complete`, `large`, `area` | trim, window, block | Complete rims, eligible large catalog craters, inner area in million km² |
| `occupied` | trim, window | One-degree rows containing eligible large craters |
| `counts` | fit, trim, window, route, draw, split, detector, block, field | Matched counts, with field order below |
| `transitions` | window, comparator, LoRA status, comparator status | Primary paired counts over 20 lists. Comparators are Mean WSP and Scratch. Status order is missed, wrong bin, correct bin. |

Route order is Mean WSP, Selected LoRA, Scratch and full fine-tuning. Detectors are ring contrast and edge voting. The first three fields in `counts` give misses, wrong bins and correct bins among complete rims. The remaining five give missed large craters, downward crossings, upward crossings into the large bin, large craters estimated at 40 km or above, and recovered large craters in the inner area.
