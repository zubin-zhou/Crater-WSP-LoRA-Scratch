"""Replay Mars comparisons from aggregated counts, without GPU or network access."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from editor import edit

base = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")
read = lambda name: json.loads((base / name).read_bytes())
for key, digest in read("manifest.json").items():
    assert hashlib.sha256((base / key).read_bytes()).hexdigest() == digest, key
data = dict(np.load(base / "original.npz", allow_pickle=False))
results = {}
regions = ["west", "east"]
budgets = [12, 96]


def weights(seed, draws=20000):
    rng = np.random.default_rng(seed)
    return tuple(np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), draws)])
                 for n in (5, 14))


def max_t(contrasts):
    values = np.stack(list(contrasts.values()))
    se = values[:, 1:].std(1, ddof=1)
    assert (se > 0).all()
    deviations = (values[:, 1:] - values[:, :1]) / se[:, None]
    threshold = np.quantile(abs(deviations).max(0), 0.95)
    return {k: [v[0], v[0]-threshold*s, v[0]+threshold*s]
            for (k, v), s in zip(contrasts.items(), se)}


def recall(n, group, name, weights):
    # Keep both splits, two circle detectors and three caps paired within draws.
    train, geo = weights
    rates = []
    for region in regions:
        hits = data[f"{region}{n}_{group}{name}"].mean((1, 2, 3))
        den = geo @ data[region]
        assert (den > 0).all()
        rates.append(100*((train/5 @ hits)*geo).sum(1)/den)
    return np.mean(rates, axis=0)


def check_inputs():
    import csv
    digest = lambda k: hashlib.sha256((base/k).read_bytes()).hexdigest()
    assert digest("preregister.md") == read("sealed.json")["pins"]["preregister.md"]
    assert digest("sealed.json") == read("prediction_seal.json")["registered"]
    assert len(read("prediction_seal.json")["lists"]) == 160
    pairs = list(csv.DictReader((base/"pairs.csv").read_text("utf8").splitlines()))
    assert len({tuple(x[k] for k in ("program","tiles","draw","split")) for x in pairs}) == len(pairs) == 40
    for r in pairs:
        for key in ("head","initial","order","exact","plan"):
            assert r["frozen_"+key] == r["adapted_"+key]
        assert r["same_donor"] == r["same_device"] == "True"
        assert (int(r["frozen_params"]),int(r["adapted_params"])) == (0,147456)
    blocks = read("blocks.json")
    seen = set()
    for row in csv.DictReader((base/"per_list.csv").read_text("utf8").splitlines()):
        key = row["area"]+row["unit"]
        i = int(row["draw"])
        j = 2*int(row["split"]) + int(row["det"])
        tag = (key,row["arm"],i,j)
        assert tag not in seen and int(row["count"]) <= 679
        seen.add(tag)
        for name, x in blocks[key]["counts"].items():
            arm, field = name.split("_")
            if arm == row["arm"]:
                assert sum(x[i][j]) == int(row[field])
    assert len(seen) == 320  # whole and unit subset for each of the 160 lists


def programs():
    w = weights(280)
    for i, group in enumerate([283, 284], 1):
        for n in budgets:
            x = np.random.default_rng(18).normal(size=(3, 32, 32))
            program = (base / f"P{i}.txt").read_text("utf8")
            scores = np.array([0.1, 0.2, 0.3])
            val = edit(program, x, scores, 0, "Q", n)
            np.testing.assert_allclose(val, edit(program, x[::-1], scores[::-1], 0, "Q", n), atol=1e-10)
            assert not edit(program, x*0, scores, 0, "Q", n).any()
        gaps = {}
        for n in budgets:
            pred = [recall(n, group, "P"+str(k), w) for k in range(6)]
            controls = {"W": recall(n, 217, "W", w), "H": recall(n, 217, "H", w),
                        "AP": recall(n, group, "AP", w), "permutation": np.mean(pred, axis=0)}
            for control, value in controls.items():
                gaps.setdefault(control, []).append(pred[0] - value)
            results[f"8/{n}/scaled{i}"] = recall(n, group, "MAG", w)[0]
            results[f"43/{n}/P{i}"] = pred[0][0]
        for control, gap in gaps.items():
            # Four comparisons per program, two budgets weighted equally.
            delta = np.mean(gap, axis=0)
            results[f"43/P{i}-{control}"] = [delta[0], *np.quantile(delta[1:], [.00625, .99375])]


def adapted():
    w = weights(286)
    changes = {}
    for n in budgets:
        scores = {}
        for name in ("W", "H", "A", "V", "XF", "XL", "YF", "YL"):
            scores[name] = recall(n, 217 if len(name) == 1 else 289, name, w)
            results[f"8/{n}/{name}"] = scores[name][0]
        for tag in ["X", "Y"]:
            changes[str(n)+tag] = scores[tag+"L"] - scores[tag+"F"]
    for tag in ["X", "Y"]:
        changes["change"+tag] = changes["96"+tag] - changes["12"+tag]
    results.update({"8/"+k: v for k,v in max_t(changes).items()})


def original_counts():
    train, geo = weights(1290, 100000)
    changes = {}
    for n in budgets:
        stats = {}
        for name in ("W", "A", "V", "XF", "XL", "YF", "YL"):
            parts = []
            for region in regions:
                complete, large, small, area = data["geo_"+region]
                counts = data[f"g_{region}{n}{name}"].mean((2, 3))
                correct, hit, big, little = [((train/5 @ x)*geo).sum(1) for x in counts]
                eligible = geo @ area
                assert (correct <= hit+1e-9).all()
                parts.append((100*correct/(geo @ complete), big/eligible, little/eligible,
                              (geo @ large)/eligible, (geo @ small)/eligible))
            west, east = parts
            rate = (west[0]+east[0])/2
            mae = sum(abs(side[j]-side[j+2]) for side in parts for j in (1,2))/4
            contrast = east[1]-west[1]
            error = abs(contrast-(east[3]-west[3]))
            stats[name] = dict(correct=rate, densityMAE=mae, gradientError=error)
            results[f"44/{n}/{name}"] = [rate[0], mae[0], contrast[0]]
        for tag in ("X", "Y"):
            for metric in stats[tag+"L"]:
                changes[str(n)+tag+"_"+metric] = stats[tag+"L"][metric]-stats[tag+"F"][metric]
    results.update({"44/"+k: v for k,v in max_t(changes).items()})


def strict_matching():
    # Axes: strip, tolerance, radius fit, route, draw, detector, band, metric.
    # Counts already sum the two splits. Rate denominators use all complete rims.
    packed = np.load(base/"strict.npz", allow_pickle=False)
    counts = packed["counts"].astype(float)
    den = packed["n"]
    train, geo = weights(278)
    rates = {}
    for r, region in enumerate(regions):
        space = packed["area"][r].sum()
        standard = counts[r, 0, 0, :, :, :, :, 4].sum((1,2,3))/20/space
        results["10/original_"+region] = standard.tolist()
        for tolerance, fit, route in np.ndindex(2,3,4):
            y = counts[r, tolerance, fit, route, ..., 0]
            per_detector = [(train @ y[:,j,:]*geo).sum(1)*10/(geo @ den[r]) for j in (0,1)]
            rates[r,tolerance,fit,route] = np.array(per_detector)
            if tolerance == 1:
                results[f"42/{region}/{fit}/{route}"] = np.mean(per_detector,axis=0)[0]
    results["10/original_E-W"] = (np.array(results["10/original_east"])-results["10/original_west"]).tolist()
    for family in ("pooled", "detector"):
        changes = {}
        for r, tol, fit, pair in np.ndindex(2, 2, 3, 2):
            hi, lo = [(1,0),(3,1)][pair]
            delta = rates[r,tol,fit,hi] - rates[r,tol,fit,lo]
            key = f"42/{family}/{r}/{tol}/{fit}/{pair}"
            if family == "pooled":
                changes[key] = delta.mean(0)
            else:
                for detector in [0, 1]:
                    changes[f"{key}/{detector}"] = delta[detector]
        results.update(max_t(changes))


def error_terms():
    # Common-area reference match, 96 fitting tiles. All rows include misses.
    terms = np.load(base/"regional.npz", allow_pickle=False)
    for arm in "WAV":
        regional = []
        for region in ("west", "east"):
            _, catalog, _, area = data["geo_"+region]
            misses, up, down, exits = terms[region+"_"+arm].astype(float)
            matched = data["g_"+region+"96"+arm][2].reshape(20,14)
            crossing = up - down - exits
            np.testing.assert_array_equal(matched, catalog[None,:] - misses + crossing)
            regional.append(np.array([-misses.sum(), crossing.sum()]) / (20*area.sum()))
        loss, flow = regional[1] - regional[0]
        results["40/terms_"+arm] = [loss, flow, loss+flow]


def held_out():
    subprocess.run([sys.executable, "-B", str(base/"recompute.py")], check=True, stdout=subprocess.DEVNULL)
    fresh = read("recomputed.json")
    assert fresh["eligible"] == {"correct": True, "absolute": False}
    assert fresh["valid"] == 20000
    for name, arm in fresh["whole"]["arms"].items():
        a, b, avg = (arm[k] for k in ("A", "B", "avg"))
        results["10/"+name] = [a["correct"], b["correct"], avg["correct"], avg["estimate"]]
        results["45/"+name] = [avg["recall"], avg["correct"],
                               (a["wrong"]+b["wrong"])/2, (a["miss"]+b["miss"])/2]
        results["46/"+name] = [a["density"], b["density"], avg["bias"],
                               avg["miss_component"], avg["cross_component"]]
    for key, effect in fresh["contrasts"].items():
        if key.endswith("absolute"):
            assert effect["ci"] is None
        results["10/"+key] = [effect["effect"], *(effect["ci"] or [])]


if __name__ == "__main__":
    check_inputs()
    programs()
    adapted()
    original_counts()
    strict_matching()
    error_terms()
    held_out()
    target = read("expected.json")
    assert set(target) == set(results)
    for key in sorted(results):
        np.testing.assert_allclose(results[key], target[key], atol=1e-8, rtol=0, err_msg=key)
        if key in {"8/96X", "8/96Y", "10/A-W_correct", "10/A-V_correct",
                   "40/terms_W", "40/terms_A", "46/W", "46/A"}:
            print(key, np.round(results[key], 5))
    (base/"replay.json").write_text(json.dumps(results, indent=2, allow_nan=False), "utf8")
    print("PASS", len(results), "checks on retained counts. No retraining or rematching.")
