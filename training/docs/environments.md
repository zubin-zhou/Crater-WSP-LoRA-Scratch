# Environments

Use separate virtual environments for scoring and training. Run the commands from the repository root. Use a fresh run name for every training attempt. No script fetches weights.

## CPU preparation and scoring

Create a virtual environment with Python 3.10 or 3.11 and install [requirements.txt](../requirements.txt). Run `python ai4ps.py doctor` and `python ai4ps.py smoke`. No PyTorch is required. After data preparation, use `python ai4ps.py verify` to check both the image inputs and the evaluation geometry.

## GPU training

Use Python 3.10. Expose exactly one GPU. Install PyTorch and torchvision for the host accelerator first. Match the original combinations below where possible. Then install the extra packages in that environment. Run the CPU score step back in the scoring environment.

| Stage | Reference stack | Additional packages |
|---|---|---|
| U-Net | K100_AI, vendor PyTorch 2.4.1 | numpy==1.26.4 |
| DINOv3 | A10, PyTorch 2.5.1+cu124, torchvision 0.20.1 | numpy==2.2.6 transformers==5.2.0 safetensors==0.7.0 |
| MOMO donors | A10, PyTorch 2.5.1+cu124, torchvision 0.20.1 | numpy==2.2.6 timm==0.6.12 |
| MOMO target | K100_AI, vendor PyTorch 2.4.1, torchvision 0.19.1 | numpy==1.26.4 timm==1.0.26 |

For example, after installing PyTorch and torchvision in the donor environment:

    python -m pip install numpy==2.2.6 timm==0.6.12
    python ai4ps.py donors momo

When using separate machines, copy the prepared inputs, the profile, and the entire donor folder under `work/runs/momo-donors`. Preserve its name and file structure. Place the original checkpoint on the target host too. Run `python ai4ps.py target momo` there. Bring the resulting `work/runs/momo` folder back to the scoring host with its original `work/west.json`.

## Compatibility limits

The CPU tests cover the CLI and scoring. The reference training runs used the GPU stacks above. Other builds may reject a deterministic operation or change numerical outputs. Report the complete software and device versions when comparing results. The driver defaults to `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the training scripts. Do not disable assertions.
