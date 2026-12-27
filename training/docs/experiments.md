# Experiment profiles

From the repository root, run `python ai4ps.py plan momo` to see settings and output paths without loading data or a model. Paths are relative to your working directory. Use `--work PATH` consistently across stages. `prepare` accepts `--raw PATH` and the transformer training stages accept `--weights PATH`.

## Customize a report

Copy [the MOMO profile](../configs/momo.json) to `local.json`. For example, keep the run name and select a single list.

```json
{"model":"momo","run":"momo","detectors":["ring"],"caps":[357]}
```

From the repository root, run `python ai4ps.py plan local.json` then `python ai4ps.py score local.json`. This replaces the CSV and summary in that run. The sealed predictions stay unchanged. Restore the six-list summary with `python ai4ps.py score momo`. The underlying score arrays always retain all six lists.

| Field | Accepted values |
|---|---|
| model | unet, dinov3, momo |
| run | A unique directory name using letters, digits, underscores and hyphens. Change it before new training. |
| detectors | A nonempty subset of ring (rim contrast) and vote (edge-normal voting) |
| caps | A nonempty subset of 178, 357 and 714 candidates per list |

The driver rejects unknown fields, duplicate entries and invalid paths. Create a new profile for a new run. Give the same profile to both MOMO training stages. Training refuses to overwrite existing runs.

## What stays fixed

The draw, allocation, training schedules, threshold policy, center catalog and matching tolerance belong to the reference experiment. A new sampling protocol requires new split and sequence checksums and evaluation validation. Changing reporting fields does not retrain the network or create an independent sample.

All three donors use 192 tiles each. LoRA selects the donor by training pixel average precision. Calibration uses separate labels. The scoring stage reads west.json only after verifying the prediction seals. U-Net includes the B control. ViT uses the W, A and V directories. Check the detector, cap and denominator before comparing a percentage.

## Local checks

Run `python -m unittest discover -s training/tests` in the CPU environment. Use `python ai4ps.py verify` after copying prepared inputs between hosts. If interrupted, keep any partial files for diagnosis and choose a fresh work directory or run name. Never use Python optimization flags that disable assertions.
