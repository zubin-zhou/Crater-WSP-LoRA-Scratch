"""Reproduce the three comparisons from local AI4PS records."""
import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare():
    print("Q1  CNN recall (%) | grayscale, equal weight per body")
    print("tiles   mean WSP   anchored D   LoRA   scratch   ridge control")
    for n in ("12", "96"):
        group = [r for r in rows("cnn.csv") if r["fit_tiles"] == n
                 and r["modality_H_elevation_P_gray"] == "P"]
        values = [mean(float(r[k + "_recall_pct"]) for r in group) for k in "WDAVB"]
        print(f"{n:>5}   {values[0]:8.2f}   {values[1]:10.2f}   {values[2]:5.2f}"
              f"   {values[3]:7.2f}   {values[4]:13.2f}")
    print("\nQ2  Pretrained minus random initialization (pp) | same full updates")
    for r in rows("vit.csv"):
        if r["region"] in ("Moon", "Mars_W"):
            model = {"d3": "DINOv3", "momo": "MOMO"}[r["model"]]
            print(f'{r["region"]:7} {model:7} {float(r["P"]) - float(r["V"]):+6.2f}')


def survey(strip):
    group = [r for r in rows("sites.csv") if r["strip"] == strip]
    lists = len({(r["draw"], r["split"], r["detector"]) for r in group})
    large = [r for r in group if float(r["catalog_km"]) >= 20]

    def status(r, arm):
        if not r[arm]:
            return "miss"
        return "large" if float(r[arm]) >= 20 else "small"

    print(f"\nQ3  Mars {strip} | DINOv3, {lists} lists, complete sites, 20 km cut")
    print(f"Catalog: {len(large)//lists}/{len(group)//lists} large ({len(large)/len(group):.2%})")
    print("route     correct bin    large among hits    true large retained/list")
    for arm in ("wsp", "lora", "scratch", "full"):
        hits = [r for r in group if r[arm]]
        upper = sum(status(r, arm) == "large" for r in hits)
        kept = sum(status(r, arm) == "large" for r in large)
        correct = sum((float(r["catalog_km"]) >= 20) == (status(r, arm) == "large") for r in hits)
        print(f"{arm:8}  {correct/len(group):10.2%}  {upper/len(hits):17.2%}  {kept/lists:25.2f}")

    def net(before):
        return sum(int(status(r, "wsp") == before and status(r, "lora") == "large")
                   - int(status(r, "lora") == before and status(r, "wsp") == "large")
                   for r in large) / lists

    recovery, correction = net("miss"), net("small")
    print(f"LoRA vs WSP: {recovery+correction:+.2f} large sites/list"
          f" = {recovery:+.2f} net recoveries {correction:+.2f} net size corrections")


def audit():
    folder = ROOT / "analysis"
    if not folder.exists():
        raise SystemExit("For --full download the complete repository (see README).")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(folder, work / "analysis")
        (work / "data").mkdir()
        for script in ("check.py", "export.py"):
            subprocess.run([sys.executable, "-I", "-B", "analysis/" + script], cwd=work, check=True)
        for a, b in [("analysis/by-body.csv", "cnn.csv"),
                     ("analysis/more/initialization.csv", "vit.csv"), ("data/sites.csv", "sites.csv")]:
            if (work / a).read_bytes() != (ROOT / "data" / b).read_bytes():
                raise SystemExit("Export mismatch: " + b)
        subprocess.run([sys.executable, "-B", "analysis/mars/replay.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/tolerance/check.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/same-donor/check.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/donor-catalog/check.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/boundaries/check.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/regions/check.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/density.py"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", "analysis/mars/shared_omissions.py",
                        "analysis/mars/original.npz"], cwd=work, check=True)
    print("PASS  Full replay and all three quickstart exports agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strip", choices=["east", "west", "both"], default="east")
    parser.add_argument("--full", action="store_true", help="also run the numerical audit")
    args = parser.parse_args()
    for line in (ROOT / "data" / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split()
        if hashlib.sha256((ROOT / "data" / file).read_bytes()).hexdigest() != digest:
            raise SystemExit("Checksum mismatch: " + file)
    compare()
    for region in (["east", "west"] if args.strip == "both" else [args.strip]):
        survey(region)
    if args.full:
        audit()
