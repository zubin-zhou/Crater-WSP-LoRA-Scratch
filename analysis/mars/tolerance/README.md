# Appendix W · Tables 47–49

Run these post hoc checks from the repository root with the [replay dependencies](../../../requirements.txt). The registered 25% analysis in Table 10 remains separate.

```bash
python -B analysis/mars/tolerance/check.py
```

Expected strict correct-bin recall is 6.55%, 10.93%, 4.96% and 19.01% for Mean WSP, Selected LoRA, scratch and pretrained full fine-tuning. The check compares both analyses to archived results, verifies matching block totals and checks the loss decomposition. It runs offline on a CPU.

| Evidence | Scope |
|---|---|
| [Tables 47 and 48](strict/) | Joint tightening, six simultaneous contrasts |
| [Table 49](replay.py) | Change one rule at a time, ten separate simultaneous contrasts across the two contributions and relative sensitivities |
| [Assignment bounds](bounds.json) | Archived extrema, checked for consistency only. Rebuilding the graph requires the original lists and catalog. |

We used [Meta DINOv3, Viking imagery and the Robbins and Hynek catalog](../README.md#credits-and-redistribution-scope). This directory distributes study code, summary counts and diagnostics only. No imagery, catalog rows, proposal coordinates, models or upstream code are included.

## Matching and outputs

On the original grid we tightened the center limit to 5% of the mean diameter and the diameter limit to 10% of the smaller diameter. We kept the inspection cap and recomputed one-to-one matches before filtering complete sites. The following commands use this directory as the working directory.

Run python -B replay.py from this folder with NumPy 2.0.2 and Python 3.9+. Compare stdout to results.json within 1e-8. The separate strict folder covers Tables 47 and 48. Both scripts start from aggregate counts.

C axes are rule (original, center only, diameter only, both), route (W Mean WSP, A Selected LoRA, V scratch, P full fine-tuning), region (A,B), draw, split, detector (ring contrast, edge voting), and paired latitude block. N gives complete site counts by region and block. Each list underwent a fresh maximum matching on all sites before filtering. The 20 km threshold and complete-site denominators stay fixed. These records exclude raw coordinates and cannot rerun the matching.

Rates are percentages. For O,L,D,B in rule order, center=(O-L+D-B)/2 and diameter=(O-D+L-B)/2, in percentage points. Overlap O-L-D+B is the excess from adding both standalone drops. It need not count individual craters. Kept is 100 B/O, a rate ratio, not a tracked subset of sites.

Tests report [lower, estimate, upper] in percentage points. The first four compare D-L for each route. Relative compares 100(D-L)/O across routes. Kept compares 100 B/O. One max-standardized family covers these ten post hoc contrasts. Leave gives extrema for D-L after excluding a paired latitude block. Region and detector entries have the same rule and route order as C. bounds.json stores additional diagnostics from independent assignment optimization, with lower and upper rates by rule and route. The smallest possible D-L is the lower D minus the upper L. These fixed-list bounds do not describe sampling variation.
