# What the checks establish

[Home](../README.md) · [Table map](guide.md) · [Training instructions](../training/README.md)

| Check | Expected agreement |
|---|---|
| Quickstart | The three CSV files match their SHA-256 entries. |
| Full replay | Archived inputs reproduce the checked paper statistics and regenerate the three CSV files byte for byte. |
| [Mars comparisons](../analysis/mars/) | The full replay also checks 182 groups of estimates against 465 archived entries, including paired effects, interval endpoints and signed density errors. It checks the link between the protocol and the archived prediction inventory without regenerating predictions. |
| [Appendix W](../analysis/mars/tolerance/) | The two post hoc analyses agree on strict counts. The replay starts at block counts and does not regenerate the matching bounds. |
| [Appendix X, Table 50](../analysis/mars/same-donor/) | Paired frozen donor and Selected LoRA, post hoc |
| [Appendix Y, Tables 10, 51–52](../analysis/mars/donor-catalog/) | Post hoc full donor fit and cross-catalog replay |
| Prepared inputs | Hashes cover four bodies, the active grayscale channel, labels, normalization and western Mars query pixels. The catalog geometry is checked separately. |
| Scoring the same masks | The tested Windows and Linux runs agreed on all 6,984 hit decisions and 24 candidate counts for the U-Net example including its ridge control. |
| Training new models | Exact weights, masks and individual hits can vary with the environment. The example is a workflow check, not an acceptance threshold for recall. |

## Why a close mean can hide different detections

In the U-Net example, the three main routes retained their ordering across two environments. Yet 342 of 5,238 decisions changed. A gained hit and a lost hit can cancel in the average. Each center contributes once to each of six detector and budget combinations, so 342 changes do not imply 342 distinct craters.

For DINOv3 and MOMO, retraining the same allocation reproduced the recorded per-site decisions on the tested systems. Some rim pixels differed. This observation applies to the tested allocation only.

## Tested paths

The U-Net accelerator check used five local catalog files, the original Ceres TIFF and 304 hash-verified crops from the remaining three mosaics. It used isolated Python environments and the host's vendor PyTorch runtime. First-time extraction from all three full mosaics together and accelerator training on other platforms remain unverified. No original rasters, model checkpoints or new predictions are distributed here. The statistical replay includes derived records and numerical inputs.

To report a discrepancy, include the revision, profile, Python version, package versions, device and first failing command. Keep restricted data and weights local.
