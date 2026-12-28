# Tables 47 and 48, exploratory analysis

Use Python 3.9+ and NumPy 2.0.2. Run `python -B replay.py` from this directory. The JSON on stdout should agree with results.json to 1e-8. Rates and differences use percent and percentage points respectively. The first two columns in regions are A and B. W, A, V, P represent Mean WSP, Selected LoRA, scratch and pretrained full fine-tuning. Detector order is ring contrast, edge voting. Leave ranges omit one paired block at a time.

counts.npz contains strict correct-bin counts C by route, region, draw, split, detector and two-row latitude block, and complete reference counts N by region and block. Each list was rematched before filtering to complete craters. This supplement starts from block counts and excludes candidate coordinates and the reference catalog. It reproduces the six post hoc intervals separately from the original Table 10 comparisons. No retraining, inference or rematching occurs during replay.
