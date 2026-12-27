# Reading the experiments

[Home](../README.md) · [Three CSV files](../data/) · [Analysis code and inputs](../analysis/)

## From a table to its evidence

| Manuscript | Starting point | What is checked |
|---|---|---|
| Tables 1–3 | [Survey caps](../analysis/caps.py) · [CNN inputs](../analysis/replay/inputs.npz) | Survey geometry, method key and four-body recall |
| Tables 4–7 | [ViT contrasts](../analysis/more/initialization.csv) · [Sites](../data/sites.csv) | Route rankings, initialization and correct-bin recall |
| Tables 8–30 | [Table checks](../analysis/verify42.py) · [Matching](../analysis/more/audit.py) · [Tolerance](../analysis/replay/tolerance/) · [Radius refits](../analysis/refit/) · [Paired controls](../analysis/paired/) | Site transitions, bounds, robustness and historical controls |
| Tables 31–32 | [Memory](../analysis/resources/profile.json) · [Area](../analysis/area/) | Recorded peaks and common-interior counts |
| Tables 33–37 | [Grouped counts](../analysis/survey/bands.json) · [Observed summaries](../analysis/survey/observed.json) · [Intervals](../analysis/survey/verify.py) | Calibration and retraining summaries, 45 simultaneous intervals across five families of 20,000 resamples each |

[check.py](../analysis/check.py) lists the execution order. Some filenames retain the revision that introduced a test. The [reference extracts](../analysis/source/) contain table rows and numeric tokens for comparison, not a compilable manuscript. Some original study IDs in audit files refer to provenance only. No external study directories are required.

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

The two commands on the home page start from stored results. A new fit requires the exact source rasters and corrected catalogs below, projection and tile definitions, rim labels, donor and target splits, initialization weights, training schedules, calibration, circle extraction and one-to-one matching. The current package does not include a portable implementation of that pipeline. The original timestamped radius refit plan retains its historical terminology for hash verification.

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
