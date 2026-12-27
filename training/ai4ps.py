"""Local runner for the western Mars reproduction examples."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
CONFIG = ROOT / "configs"
MODELS = {"unet": "train", "dinov3": "vit", "momo": "momo"}
NAMES = {"W": "WSP", "A": "Selected LoRA", "V": "Scratch", "B": "Ridge control"}


def load(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run(script, *args):
    subprocess.run(
        [sys.executable, "-E", "-s", "-B", SRC / (script + ".py"), *args], check=True
    )


def profile(path):
    f = Path(path)
    if not f.is_file():
        f = CONFIG / (path + ".json")
    c = load(f)
    check(
        set(c) == {"model", "run", "caps", "detectors"},
        "Expected model, run, caps and detectors only.",
    )
    check(c["model"] in MODELS, "Unknown model")
    import re

    check(
        isinstance(c["run"], str)
        and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", c["run"]),
        "Use a simple run name",
    )
    for field, choices in [("caps", [178, 357, 714]), ("detectors", ["ring", "vote"])]:
        values = c[field]
        check(
            isinstance(values, list)
            and values
            and len(set(values)) == len(values)
            and all(x in choices and type(x) is type(choices[0]) for x in values),
            "Invalid " + field,
        )
    return c


def summarize(c, output):
    import numpy as np
    import csv
    import io

    detectors = ["ring", "vote"]
    budgets = [178, 357, 714]
    lines = io.StringIO()
    writer = csv.writer(lines)
    writer.writerow(
        ["route", "detector", "cap", "candidates", "hits", "centers", "recall_pct"]
    )
    results = {}
    for key in "WAVB" if c["model"] == "unet" else "WAV":
        if c["model"] == "unet":
            i = load(output / "fit.json")["keys"].index(key)
            with np.load(output / "mola_U0PA_128.npz") as f:
                h, n = f["h"][i, 0], f["u"][i, 0]
        else:
            with np.load(output / key / "west.npz") as f:
                h, n = f["h"][0], f["count"][0]
        check(
            h.shape == (2, 3, 291) and n.shape == (2, 3), "Unexpected score dimensions"
        )
        hits = []
        for detector in c["detectors"]:
            for cap in c["caps"]:
                j, k = detectors.index(detector), budgets.index(cap)
                value = int(h[j, k].sum())
                check(0 <= value <= n[j, k] <= cap, "Invalid counts")
                hits.append(value)
                writer.writerow(
                    [
                        NAMES[key],
                        detector,
                        cap,
                        n[j, k],
                        value,
                        291,
                        f"{100 * value / 291:.6f}",
                    ]
                )
        results[key] = {
            "hits": sum(hits),
            "decisions": 291 * len(hits),
            "recall_pct": 100 * sum(hits) / (291 * len(hits)),
        }
        print(f"{NAMES[key]:16} {results[key]['recall_pct']:6.2f}%")
    (output / "scores.csv").write_bytes(lines.getvalue().encode())
    (output / "summary.json").write_text(
        json.dumps({"profile": c, "results": results}, indent=2)
    )
    print("Saved", output / "scores.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "doctor",
            "smoke",
            "prepare",
            "verify",
            "train",
            "donors",
            "target",
            "score",
            "plan",
        ],
    )
    parser.add_argument("profile", nargs="?", help="unet, dinov3, momo or a JSON path")
    parser.add_argument(
        "--work",
        type=Path,
        default=Path("work"),
        help="Contains inputs, west.json and runs",
    )
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    action = args.action
    check(__debug__ and not os.getenv("PYTHONOPTIMIZE"), "Enable Python assertions")
    check(sys.version_info >= (3, 10), "Use Python 3.10 or 3.11")
    work = args.work.resolve()
    inputs = work / "inputs"
    west = work / "west.json"
    if action in ("smoke", "doctor"):
        run("selfcheck", action)
        return
    if action == "prepare":
        check(not inputs.exists() and not west.exists(), "Use a fresh --work directory")
        run("ingest", args.raw.resolve())
        work.mkdir(parents=True, exist_ok=True)
        run("prepare", args.raw.resolve(), inputs)
        run("survey", args.raw.resolve(), west)
    if action in ("prepare", "verify", "score"):
        check(west.is_file(), "Missing west.json. Run prepare first.")
        check(
            hashlib.sha256(west.read_bytes()).hexdigest()
            == "b78b65d0844b0eaac1efb5b9b0ed7b3c6e5ee5c8682c25d8145c75520b19f55b",
            "Unexpected west.json. Rebuild from the original catalog.",
        )
        if action != "score":
            run("check_inputs", inputs)
            return
    check(args.profile, "Select unet, dinov3, momo or a profile JSON")
    c = profile(args.profile)
    model = c["model"]
    output = work / "runs" / c["run"]
    donors = output.with_name(output.name + "-donors")
    if action == "plan":
        print(json.dumps(c, indent=2))
        print("Inputs:", inputs, "\nRun:", output)
        return
    if action == "score":
        check(output.is_dir(), "Missing run folder: " + str(output))
        if (output / "run.json").exists():
            check(load(output / "run.json")["model"] == model, "Model mismatch")
        for directory in [output] if model == "unet" else [output / k for k in "WAV"]:
            seal = load(directory / "seal.json")
            key = "masks" if model == "unet" else "maps"
            for filename, expected in [
                (key + ".npz", seal[key]),
                ("lock.json", seal["lock"]),
                ("fit.json", load(directory / "lock.json")["fit"]),
            ]:
                path = directory / filename
                check(
                    hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                    "Checksum mismatch: " + str(path),
                )
        run("evaluate" if model == "unet" else "score_vit", output, west)
        summarize(c, output)
        return
    check(
        (model == "momo") == (action in ("donors", "target")),
        "Use donors then target for MOMO and train for U-Net or DINOv3",
    )
    dest = donors if action == "donors" else output
    check(not dest.exists(), "Run exists. Change the run name or --work.")
    check(inputs.is_dir(), "Missing inputs. Run prepare first.")
    run("check_inputs", inputs)
    if action == "target":
        check((donors / "run.json").is_file(), "Complete MOMO donors first.")
    extra = [] if model == "unet" else [args.weights.resolve()]
    tail = (
        []
        if model != "momo"
        else ([action] if action == "donors" else [action, donors])
    )
    run("device", model, *extra)
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(MODELS[model], inputs, *extra, dest, *tail)
    (dest / "run.json").write_text(
        json.dumps(dict(c, stage=action, python=sys.version), indent=2)
    )


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        subprocess.CalledProcessError,
    ) as e:
        sys.exit("AI4PS: " + str(e))
