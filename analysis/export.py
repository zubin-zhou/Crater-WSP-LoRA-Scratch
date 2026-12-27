"""Export the paired site records from the reference matching at 25% tolerance."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"


def load(name):
    return json.loads((ROOT / "more" / (name + ".json")).read_bytes())


def export(path):
    graphs = load("graph25")["items"]
    refs = load("ref")
    with path.open("w", encoding="utf8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow("strip draw split detector site band catalog_km wse lora scratch full".split())
        for strip, ref in refs.items():
            for draw in range(5):
                for split in range(2):
                    for detector in range(2):
                        matches = []
                        for arm in "MAVP":
                            view = graphs[f"d3.{draw}.{split}.{arm}.{strip}"]["views"][detector]
                            matches.append({j: round(10 + 70 * view["template"][i] / 26, 8)
                                            for i, j in view["chosen"]})
                        for j, keep in enumerate(ref["complete"]):
                            if keep:
                                out.writerow([strip, draw, split, detector, j, ref["band"][j],
                                              ref["diameter"][j], *(m.get(j, "") for m in matches)])


if __name__ == "__main__":
    export(DATA / "sites.csv")
