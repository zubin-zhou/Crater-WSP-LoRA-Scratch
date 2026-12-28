# Same donor, different updates. Same lists, different catalogs.

From the repository root, run `python -B analysis/mars/donor-catalog/check.py` with NumPy installed. The [full replay](../../../README.md) includes this check.

| Paper result | What stays fixed | What changes |
|---|---|---|
| Table 10, Donor full fit | Screened lunar donor, 96 fitting tiles, eight calibration tiles, 256 steps and cap 679 | Full encoder updates. No new density estimate. |
| Table 51 | Initial head, training batches and donor for each pair | Full fine-tuning versus LoRA or a frozen encoder. Learning rates depend on the fit and each fit has its own threshold. |
| Table 52 | 200 lists from the four original pipelines and the frozen donor | Reference centers, diameter definitions and eligible sites. The new full donor fit is excluded. |

These checks are post hoc. The two families cover four and eight contrasts separately. Each uses 20,000 paired bootstrap replicates (seed 296), independently resampling five training draws and eleven paired latitude blocks. Keep splits and detectors together and weight regions equally. Misses count against correct-bin recall at 20 km. The original rule allows center and diameter errors up to 25% of reference diameter. Strict matching uses 5% of mean diameter for the center and 10% of the smaller diameter for size.

The check compares shared counts with Appendices W and X, recomputes rates and intervals, and verifies the arithmetic in a different order. It starts after one-to-one matching. It does not regenerate lists, assignments or matching bounds. Use `python -B analysis/mars/donor-catalog/replay.py` for all estimates including regional and detector summaries.

## Sources and changes

Danyang Liu, Weiming Cheng, Zhen Qian, Jia Liu, Jianzhong Liu and Xunming Wang (2024). [A Global Catalog of Martian Impact Craters with Actual Boundaries and Degradation Degrees, v1](https://doi.org/10.5281/zenodo.11514787), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [catalog paper](https://doi.org/10.1016/j.jag.2024.103952). We checked centers against bounding boxes, filtered two regions and 10–80 km sites, used both reported diameters and equivalent diameters from spherical polygon areas (radius 3396.19 km), matched lists, and aggregated complete-site counts by block. Both readings use the same catalog. They cannot establish true abundance.

The original reference uses the [corrected Robbins and Hynek catalog](https://craters.sjrdesign.net/). We acknowledge the U.S. Geological Survey for Viking MDIM 2.1 and Meta for [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). See [upstream sources](../../../training/docs/data.md). This directory contains aggregate statistics and our analysis code. It includes no imagery, per-crater records, coordinates, model weights or third-party implementations.

## Reading the arrays

- p0.npz uses the same-donor full fine-tuning control on the corrected Robbins catalog. p1.npz reuses the previous five arms and adds two readings of the Liu et al. catalog. The Robbins slice in p1 is for verification only.
- C axes are catalog, rule, arm, region, draw, split, extractor, and latitude block. C counts correctly binned complete catalog craters. N axes are catalog, region and block, including misses. lens axes are arm, region, draw, split, extractor. Archive arrays contain integers only.
- Catalog order is Robbins, Liu_field and Liu_rim where present. The last two use the reported diameter and the area-equivalent diameter from spherical integration of rim polygons.
- Rule order is original and strict. Regions are A and B. Extractor order is ring contrast and edge-normal voting. Labels W, A, V, P, H, F denote mean WSP, selected LoRA, task-level retraining from scratch, full fine-tuning from the original pretrained encoder, frozen selected donor with a fitted head, and full fine-tuning from that selected donor. A as an arm always means LoRA.
- Mean, regional, and detector outputs use rule then arm, with a final region or extractor axis where applicable. Rates are percentages. Differences use percentage points. Contrast fields are estimate, lower and upper simultaneous 95% limits, then minimum and maximum over eleven leave-one-block-out estimates. Each family uses a separate joint critical value. The two regions receive equal weight.
- The *_qa.json files hold the lower and upper correct-bin totals attainable among maximum-cardinality one-to-one assignments, summed over 20 lists per region per arm, and counts of lists whose totals can vary. Axes are catalog, rule, arm, region, then optional lower/upper. These are conditional sensitivity bounds. They do not quantify sampling uncertainty.
