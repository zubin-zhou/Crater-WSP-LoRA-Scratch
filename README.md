<h1 align="center">WSP vs LoRA vs Training from Scratch</h1>
<p align="center"><strong>How Model Choice Shapes Planetary Crater Counts</strong></p>
<p align="center">
  <a href="kits/AI4PS-Quickstart.zip"><strong>Quickstart ZIP</strong></a> &nbsp;·&nbsp;
  <a href="docs/guide.md">Paper results</a> &nbsp;·&nbsp;
  <a href="training/README.md">Train a model</a> &nbsp;·&nbsp;
  <a href="training/docs/data.md">Data and weights</a>
</p>
<p align="center">Moon &nbsp;·&nbsp; Mars &nbsp;·&nbsp; Mercury &nbsp;·&nbsp; Ceres</p>

**[Figure and table index (v57)](analysis/index-v57.csv)** · [G. Diameters and detectors](analysis/mars/geometry/) · [H. Latitude boundaries](analysis/mars/boundaries/) · [I. Two new region pairs](analysis/mars/regions/)

**Which training strategy recovers more craters in the right size bin when a survey team can inspect only a fixed number of candidates?** Weight-space programming (WSP) combines aligned donor weights. Selected LoRA adapts a donor with low-rank updates. Training from scratch fits a randomly initialized network.

## Start here

Run commands from the repository root. Start with the first row for a quick check without installing packages.

| Goal | Command | What you need |
|---|---|---|
| Read the three main comparisons | `python ai4ps.py replay` | Python 3.9+ |
| [Check original and new surveys](#full-statistical-replay) | `python ai4ps.py replay --full` | CPU and [replay packages](requirements.txt) |
| [Check density errors and band omissions](analysis/mars/density.md) | `python -B analysis/mars/density.py` | CPU and NumPy 2.0.2 |
| [Test hypothetical shared omissions (Appendix E.1)](analysis/mars/density.md#shared-omissions) | `python -B analysis/mars/shared_omissions.py` | Python 3.9+ |
| [Replay the two new Mars pairs](analysis/mars/regions/) | `python -B analysis/mars/regions/check.py` | CPU and NumPy 2.0.2 |
| [Test the detectors](#train-on-western-mars) | `python ai4ps.py smoke` | CPU and [training preparation packages](training/requirements.txt) |
| [Inspect a training profile](training/docs/experiments.md) | `python ai4ps.py plan momo` | Python 3.10 or 3.11 |
| [Fit and score models](training/README.md) | `python ai4ps.py prepare` then follow the backbone guide | Local products and a compatible accelerator |

For the standalone [Quickstart ZIP](kits/AI4PS-Quickstart.zip), extract it and run `python reproduce.py`. That command also remains available in the full repository.

## Reproduce the results

![Eastern Mars. Scratch comes closest to the catalog share of large craters but retains only 5.50 of 31 per list, compared with 11.50 for selected LoRA.](docs/overview.png)

On eastern Mars, training from scratch gets close to the catalog fraction of large craters (28.22% vs 29.25%). Yet it keeps only **5.50 of 31** large sites per list. Tracing the same sites across routes reveals which craters went missing and which crossed the 20 km boundary.

| Question | What to inspect | Open the records |
|:--|:--|:--|
| **Q1** When does each route lead? | Compare 12 and 96 fitting tiles. A screened single donor leads on grayscale at 12. At 96, selected LoRA and scratch both surpass all five CNN WSP rules on average. | [Four-body results](data/cnn.csv) |
| **Q2** Which training choices drive the gap? | Hold full updates fixed. Pretraining adds 19.01 to 38.88 recall points on the Moon and western Mars across two ViTs. | [Initialization controls](data/vit.csv) |
| **Q3** Which craters enter the size distribution? | Follow 275 complete sites across 20 paired lists per strip. Use `python ai4ps.py replay --strip both` for both regions. | [5,500 paired records](data/sites.csv) |

The [Mars comparisons](analysis/mars/) test the two generated WSP programs with and without LoRA. In the first held-out pair (A and B), Selected LoRA gains **8.19 percentage points** over Mean WSP and **22.20** over training from scratch in correct-bin recall. These results use DINOv3 at 96 fitting tiles and eight calibration tiles. Pretrained full fine-tuning scores highest. All four pipelines underestimate the regional density difference. That comparison is descriptive because only 11 eligible large craters fall in region A.

In [two further pairs](analysis/mars/regions/), Selected LoRA beat training from scratch by **15.28 and 18.67 points** in correct-bin recall. Most of the gain came from recovering missed craters. Both comparisons with Mean WSP remained uncertain. All three routes preserved the regional order but underestimated the catalog density gap. Density comparisons are descriptive.

## Full statistical replay

In a fresh Python 3.10 environment, run:

```bash
python -m pip install -r requirements.txt
python ai4ps.py replay --strip both --full
```

The replay reads archived experimental outputs, reruns the paired analyses in a temporary folder and checks all three CSV exports byte for byte. It also runs 182 checks on the Mars counts and the [post hoc checks for Tables 47–49](analysis/mars/tolerance/). The last line is `PASS  Full replay and all three quickstart exports agree.` See the [paper guide](docs/guide.md) and [historical table index](analysis/mars/table-map.csv). The standalone ZIP covers the three original CSV files only. The full replay starts from archived records and counts. It does not rerun training, inference or the original catalog matching for the new regions.

Use the [v57 index](analysis/index-v57.csv) for the current numbers. Some items draw on multiple sources. Older guides and commands below use the [legacy numbering](analysis/mars/table-map.csv). The full replay includes [Appendix H](analysis/mars/boundaries/) and [Appendix I](analysis/mars/regions/). Run `python -B analysis/mars/geometry/check.py` separately for Appendix G.

The full replay includes [Table 50](analysis/mars/same-donor/). Run `python -B analysis/mars/same-donor/check.py` for the post hoc same-donor comparison alone.

[Tables 10, 51 and 52](analysis/mars/donor-catalog/) cover full fine-tuning from the same donor and a second reference catalog. Run `python -B analysis/mars/donor-catalog/check.py` to print the new Table 10 row, rates and simultaneous intervals.

To check only Tables 47–49, run `python -B analysis/mars/tolerance/check.py`. Under the tighter rules, Selected LoRA retains 10.93% of complete craters in the correct bin. All three routes lose more recall when tightening the center rule alone than when tightening the diameter rule alone.

## Train on western Mars

Use a **separate environment** for preparation and scoring. The replay and image-processing stacks pin different NumPy and SciPy versions. With Python 3.10 or 3.11:

```bash
python -m pip install -r training/requirements.txt
python ai4ps.py doctor
python ai4ps.py smoke
```

The smoke test generates a synthetic rim and checks both detectors and one-to-one matching. No imagery, model checkpoint or accelerator is needed for this step.

The [training example](training/README.md) uses U-Net, DINOv3 and MOMO on one western Mars allocation with 96 fitting tiles, eight calibration tiles and 291 reference centers. Supply the [original products and checkpoints](training/docs/data.md). Training writes new predictions to `work/runs/`. Read [what was verified](docs/validation.md) before comparing them with the paper.

**Scope.** Archived comparisons cover the manuscript experiments. The training example covers one region and one allocation. Its recall uses all 291 centers and three inspection budgets. The Q3 size-bin analysis above restricts the sample to complete sites. These denominators answer different questions.

<details>
<summary>Version and earlier experiments</summary>

The table numbering follows manuscript revision 48.7. Record the Git commit when reporting results. The [earlier 960-record study](legacy/) uses a different protocol. Its command is `python legacy/reproduce.py`. Keep its results separate from this release.

</details>
