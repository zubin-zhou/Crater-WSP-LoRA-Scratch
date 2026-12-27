import sys
from pathlib import Path

try:
    import torch

    model = sys.argv[1]
    if model == "unet":
        import train
    else:
        root = Path(sys.argv[2])
        if model == "momo":
            import momo

            files = [momo.WEIGHTS["momo"][0]]
        else:
            import vit
            from transformers import DINOv3ViTConfig, DINOv3ViTModel

            files = [
                Path(vit.DIR["d3"]) / k
                for k in [
                    "model.safetensors",
                    "config.json",
                    "preprocessor_config.json",
                ]
            ]
        for k in files:
            if not (root / k).is_file():
                sys.exit(f"Missing checkpoint file: {root / k}")
except ImportError as e:
    sys.exit(f"{e}. Check docs/environments.md for the selected training stage.")
if torch.cuda.device_count() != 1:
    sys.exit("Expose exactly one CUDA or ROCm device to train.")
print(torch.__version__, torch.cuda.get_device_name(0))
