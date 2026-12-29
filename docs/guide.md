# Reading the experiments

[Home](../README.md) · [Three CSV files](../data/) · [Analysis code and inputs](../analysis/)

## Current paper

Find the figure or table number and page in the [v57 index](../analysis/index-v57.csv). Multiple rows identify different evidence for the same item. Table 7 separates the first pair from two new pairs. [Appendix I](../analysis/mars/regions/) replays the new panel and Tables 33–35 with `python -B analysis/mars/regions/check.py`. Use [Appendix H](../analysis/mars/boundaries/) for Table 32 and [Appendix G](../analysis/mars/geometry/) for Tables 30–31.

## Original analysis numbering

The [table index](../analysis/mars/table-map.csv) maps all 52 tables to the original reference numbers or to new analyses. Tables 1 and 11 summarize prior work and practical recommendations. They do not report separate experiments.

| Paper tables | Evidence | What to check |
|---|---|---|
| 2–4 | [Survey caps](../analysis/caps.py) · [CNN inputs](../analysis/replay/inputs.npz) | Survey geometry, methods and four-body recall |
| 5–7, 9 | [ViT contrasts](../analysis/more/initialization.csv) · [Sites](../data/sites.csv) | Route rankings, initialization and correct-bin recall. Table 9 adds counts from paired records. |
| 8, 43 | [Mars programs](../analysis/mars/) · [Paired runs](../analysis/mars/pairs.csv) | Separate the choice of starting weights from the effect of enabling LoRA. |
| 47–49 | [Post hoc matching checks](../analysis/mars/tolerance/) | Strict recall, six pairwise contrasts and a separate ten-contrast analysis of center and diameter tolerances |
| [Appendix X, Table 50](../analysis/mars/same-donor/) | Paired frozen donor and Selected LoRA, post hoc | Four simultaneous intervals under two matching rules |
| [Appendix Y, Tables 10, 51–52](../analysis/mars/donor-catalog/) | Post hoc full donor fit and cross-catalog replay | Four update contrasts and eight catalog contrasts |
| 10, 45–46 | [Regional counts](../analysis/mars/blocks.json) · [Protocol](../analysis/mars/preregister.md) | Original comparisons in two new regions. See Appendix Y for the added row. The density comparison is descriptive. |
| 12–34 | [Table checks](../analysis/verify42.py) · [Matching](../analysis/more/audit.py) · [Tolerance](../analysis/replay/tolerance/) · [Radius refits](../analysis/refit/) · [Paired controls](../analysis/paired/) | Site transitions, bounds, robustness and historical controls |
| 35–36 | [Memory](../analysis/resources/profile.json) · [Area](../analysis/area/) | Recorded peaks and common-interior counts |
| 37–41 | [Grouped counts](../analysis/survey/bands.json) · [Observed summaries](../analysis/survey/observed.json) · [Intervals](../analysis/survey/verify.py) | Calibration and retraining summaries, 45 simultaneous intervals across five families of 20,000 resamples each |
| 40, 42, 44 | [Mars replay](../analysis/mars/replay.py) | Signed error terms for three routes, stricter matching and original-strip density errors |

Run `python ai4ps.py replay --strip both --full` from the root after installing [the replay packages](../requirements.txt). This runs all analyses in a temporary directory. See [Mars results](../analysis/mars/) for a smaller run that keeps the output files. The original checks and archived extracts use the old numbers.

[check.py](../analysis/check.py) lists the original execution order. Some filenames retain the revision that introduced a test. The [reference extracts](../analysis/source/) contain table rows and numeric tokens for comparison, not a compilable manuscript. Some original study IDs in audit files refer to provenance only. No external study directories are required.

## Q1 · Budget and body

Each row in **cnn.csv** is one body, modality and fitting budget. Read `mola` as Mars, `lunar` as Moon, H as elevation and P as grayscale. Eight calibration tiles are additional. The displayed means weight bodies equally after aggregation over two CNNs and three inspection caps. The denominator column includes repeated evaluations. Do not interpret it as unique craters.

| Key | CNN route |
|---|---|
| W, T, I | Uniform averaging, sign election, singular-value flattening |
| C, D | Activation regression with a mean or selected-donor prior |
| G, A | LoRA from a mean or selected donor |
| V, B | Training from scratch, screened donor with ridge head |

Use the same rule across bodies for the overall comparison. The best rule in each row is a descriptive label. Picking each body's winner gives a different estimand.

## Q2 · Training controls

**vit.csv** reports recall percentages. W is mean WSP, A is selected LoRA, H trains the selected donor's head, and A0 applies LoRA directly to the pretrained weights. V trains from scratch. P fully updates the pretrained model. P minus V isolates initialization under matched full updates. A minus V also changes which parameters are updated. Mars_E is reported separately from the western Mars and lunar comparison. The memory records cover a single paired draw and split per configuration.

## Q3 · Follow a site

In **sites.csv**, filter by strip and site, then compare the four route columns within each row. A site index is local to a strip. The five draws, two splits and two detectors form 20 lists per strip. Each cell gives the matched diameter in km. An empty cell means no assigned match. Site IDs and bands are indices, not coordinates.

* The DINOv3 comparison uses 96 fitting tiles, eight calibration tiles and one survey cap (255 east, 357 west). The reference matching pairs proposals and catalog entries one to one within 25% center and diameter tolerances relative to catalog diameter. [Export code](../analysis/export.py) reads the chosen pairs from the archived graphs.
* Complete sites pass the survey boundary check at their catalog diameter. The size bins split at 20 km, including 20 in the upper bin. Correct-bin recall divides same-bin matches by all complete sites. Large share divides upper-bin predictions by all assigned hits, pooled across lists.
* For large catalog sites, count transitions from missed to correctly large and subtract the reverse. Repeat for small to large. Divide each net count by 20. These components depend on matching. The full replay checks alternatives.
* The common-interior density study uses a stricter area mask and a 10 to 40 km window. Its east–west difference is a diagnostic of differential misses. It cannot establish a geological age difference. The two strips are reused across analyses.

## What a raw-data rerun would require

The statistical replay starts from derived records. For a fresh fit, follow the [western Mars training guide](../training/README.md) and use its [specific image and checkpoint list](../training/docs/data.md). The provider table below covers the broader manuscript, including elevation products. See [validation scope](validation.md) for the limits of cross-environment comparisons. The original timestamped radius refit plan retains its historical terminology for hash verification.

## Input sources and terms

These links identify the original data. No downloads are needed for either replay.

| Body | Elevation | Grayscale | Catalog |
|---|---|---|---|
| Moon | [SLDEM2015](https://pgda.gsfc.nasa.gov/products/54) | [LROC WAC](https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m) | [LROC and Head via DeepMoon](https://github.com/silburt/DeepMoon) |
| Mars | [MOLA MEGDR](https://pds-geosciences.wustl.edu/missions/mgs/megdr.html) | [Viking MDIM 2.1](https://astrogeology.usgs.gov/search/map/viking_mdim2_1_grayscale_global_mosaic_232m) | [Robbins and Hynek](https://doi.org/10.1029/2011JE003966), [2020 correction](https://craters.sjrdesign.net/) |
| Mercury | [MESSENGER v2](https://astrogeology.usgs.gov/search/map/mercury_messenger_global_dem_665m) | [MDIS BDR](https://astrogeology.usgs.gov/search/map/mercury_messenger_mdis_global_basemap_bdr_166m) | [Kinczyk et al., v1 (2020)](https://doi.org/10.17632/35nvbpfggx.1) |
| Ceres | [Dawn HAMO DTM](https://astrogeology.usgs.gov/search/map/ceres_dawn_fc2_hamo_global_dtm_137m) | [HAMO clear](https://dawngis.dlr.de/data/Ceres/mosaic_ceres.php) | [Zeilnhofer and Barlow, v2 (2021)](https://astrogeology.usgs.gov/search/map/ceres_dawn_zeilnhofer_crater_database_2020) |

Mercury catalog and [MOMO](https://huggingface.co/Mirali33/MOMO) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [DINOv3](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) is subject to the [Meta DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license/). Credits apply to the original sources. The released CSV files contain derived statistics and matched site records.

## Troubleshooting

The statistical checks were tested on Windows with Python 3.9.2 and the pinned packages. Keep assertions enabled. Use the ZIP or a clean Git checkout if a digest fails. Spreadsheet editors may alter CSV bytes. For a clean environment run `python -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell before installing the requirements.
