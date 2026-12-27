<h1 align="center">AI4PS</h1>

<p align="center"><strong>Weight-Space Programming, LoRA or Training from Scratch?<br>How Model Choice Shapes Planetary Crater Counts</strong></p>
<p align="center"><a href="docs/data.md">Get the data</a> · <a href="docs/environments.md">Set up training</a> · <a href="docs/experiments.md">Configure a run</a> · <a href="tests/test_workflow.py">Tests</a></p>
<p align="center">Moon · Mercury · Ceres → Western Mars<br>3 backbones · 3 adaptation routes · 2 detectors · 3 inspection budgets</p>

**How many known craters can a survey recover with a fixed inspection budget?** This training kit follows the same 291 catalog centers from predicted rim masks to ranked candidates and one-to-one matches. The example holds out eight tiles for calibration and uses 96 for fitting.

| Route | What is learned on Mars? |
|---|---|
| WSP | A prediction head on the mean of three aligned donor updates |
| Selected LoRA | Low-rank updates and a head after selecting a donor on the training tiles |
| Scratch | The entire randomly initialized network |

## Try it on CPU

Start in the [repository root](../README.md) with Python 3.10 or 3.11. No GPU, downloads of imagery or model credentials are needed for this check.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell users run .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r training/requirements.txt
python ai4ps.py doctor
python ai4ps.py smoke
```

Look for `PASS: synthetic rim, empty tile and one-to-one matching.` This checks both detection methods on generated inputs. It does not reproduce a paper result.

## Reproduce the western Mars example

1. Put the [nine original products](docs/data.md) under `raw/`. In the CPU environment, run `python ai4ps.py prepare` once. This also creates the independent evaluation geometry.
2. Switch to the [training environment](docs/environments.md) for your chosen backbone. Run the middle column below.
3. Switch back to the CPU environment for the last column.

| Backbone | Train on one accelerator | Score on CPU |
|---|---|---|
| U-Net | `python ai4ps.py train unet` | `python ai4ps.py score unet` |
| DINOv3 | `python ai4ps.py train dinov3` | `python ai4ps.py score dinov3` |
| MOMO | `python ai4ps.py donors momo` then `python ai4ps.py target momo` | `python ai4ps.py score momo` |

Open `work/runs/<run>/scores.csv` for each detector and budget. The average in `summary.json` counts each center once per selected list. Six lists give 1,746 decisions per route, not 1,746 distinct craters. U-Net also includes a ridge control.

## Scope

This training directory covers one western Mars draw and allocation. It does not include upstream data, weights, predictions or paper tables. Cross-device retraining may change masks and individual matches. Use the [experiment guide](docs/experiments.md) to inspect the protocol before comparing runs.
