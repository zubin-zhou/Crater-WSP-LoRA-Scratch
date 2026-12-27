import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import zipfile, io


def arrays(file):
    result = {}
    with zipfile.ZipFile(file) as archive:
        for name in archive.namelist():
            b = archive.read(name)
            stream = io.BytesIO(b)
            assert np.lib.format.read_magic(stream) == (1, 0)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            assert not dtype.hasobject
            result[name[:-4]] = np.frombuffer(
                b, dtype=dtype, offset=stream.tell()
            ).reshape(shape, order="F" if fortran else "C")
    return result


import os, sys, time, json, math, hashlib, copy, gc, ctypes
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def dg(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def out(f, x):
    t = f.with_suffix(".part")
    t.write_text(json.dumps(x, allow_nan=False))
    t.replace(f)


from safetensors import safe_open

pins = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
filehash = sha
DIR = {"d3": "dinov3-vitb16-lvd1689m", "sig": "siglip2"}
HASH = {
    "d3": [
        "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b",
        "3c9cc418f4622fd6d5587fd142b6f3cba0ba6a69f67ced907d8b7f26118451ec",
        "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7",
    ],
    "sig": [
        "fa34f822f016dbb167d8d0e3a8af99b5e199aa28573360d4295252b9ec418e2a",
        "172e39dbf0143b8fe22d2f08921730eb8c397967e58cb37d133161e28aa34104",
        "d14ba2ee3fd816f3de8abaddc31953565128eaf37c73ad4bed32101a98465aff",
    ],
}


def dino(tag, random=False):
    root = ROOT / DIR[tag]
    assert [
        filehash(root / f)
        for f in ["model.safetensors", "config.json", "preprocessor_config.json"]
    ] == HASH[tag]
    config = json.loads((root / "config.json").read_bytes())
    prep = json.loads((root / "preprocessor_config.json").read_bytes())
    if tag == "d3":
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        cfg = DINOv3ViTConfig.from_dict(config)
        cfg._attn_implementation = "eager"
        m = DINOv3ViTModel(cfg)
    else:
        from transformers import SiglipVisionConfig, SiglipVisionModel

        cfg = SiglipVisionConfig.from_dict(config["vision_config"])
        cfg._attn_implementation = "eager"
        m = SiglipVisionModel(cfg)
    assert cfg.image_size == prep["size"]["width"] == prep["size"]["height"]
    if random:
        return m, prep
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as f:
        state = {
            k: f.get_tensor(k)
            for k in f.keys()
            if tag == "d3" or k.startswith("vision_model.")
        }
        if tag == "d3" and set(state) != set(m.state_dict()):
            state = {
                ("model." + k if k.startswith("layer.") else k): w
                for k, w in state.items()
            }
        assert set(state) == set(m.state_dict()), (
            list(set(state) - set(m.state_dict()))[:6],
            list(set(m.state_dict()) - set(state))[:6],
        )
        m.load_state_dict(state, strict=True)
    m = m.eval()
    assert all(p.isfinite().all() for p in m.parameters())
    return m, prep


def pretrained(tag):
    if tag == "d3r":
        return dino("d3", True)[0]
    if tag == "d3":
        m, prep = dino(tag)
        print("dino prep", prep)
        return m
    raise ValueError(tag)


def policy(z, t):
    assert z.dtype == np.float32 and z.shape == t.shape and np.isfinite(z).all()
    assert z.size % 64 == 0 and np.max(np.abs(z)) < 1.0e12
    hit = t.astype(bool, copy=False)
    step = z.size // 64
    s = np.sort(z, axis=None)
    ends = np.empty(65, dtype="f4")
    ends[0] = -1.0e20
    ends[64] = 1.0e20
    ends[1:64] = s[step::step]
    bins = np.searchsorted(ends, z, side="right")
    total = np.bincount(bins.ravel(), minlength=66)[1:][::-1].cumsum()[::-1]
    tp = np.bincount(bins[hit], minlength=66)[1:][::-1].cumsum()[::-1]
    un = total - tp + int(hit.sum())
    exact = tp / un
    win = int(exact.argmax())
    ties = np.where(tp * un[win] == un * tp[win])[0]
    win = int(ties[-1])
    j = np.arange(1, 64) * step
    lt = np.searchsorted(s, ends[1:64], "left")
    le = np.searchsorted(s, ends[1:64], "right")
    assert (lt <= j).all() and (le > j).all() and (total[1:64] == z.size - lt).all()
    return dict(
        index=win,
        cut=float(ends[win]),
        candidates=ends.tolist(),
        ties=ties.tolist(),
        tp=tp.tolist(),
        union=un.tolist(),
        positive=int(hit.sum()),
        less=lt.tolist(),
        atmost=le.tolist(),
        useful=len(set(total.tolist()) - {0, z.size}),
    )


class Low(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.a = nn.Linear(768, 4, bias=False)
        self.b = nn.Linear(4, 768, bias=False)
        nn.init.zeros_(self.b.weight)
        if m.out_features == 2304:
            self.c = nn.Linear(768, 4, bias=False)
            self.d = nn.Linear(4, 768, bias=False)
            nn.init.zeros_(self.d.weight)

    def forward(self, x):
        z = self.b(self.a(x))
        if hasattr(self, "c"):
            z = torch.cat((z, torch.zeros_like(z), self.d(self.c(x))), -1)
        return self.m(x) + z


def encode(net, t, m):
    t = (t - t.mean((1, 2), keepdim=True)) / t.std(
        (1, 2), unbiased=False, keepdim=True
    ).clamp_min(1e-6)
    u = F.interpolate(
        (t[:, None].clamp(-3, 3) + 3) / 6, 224, mode="bilinear", align_corners=False
    )
    if m.startswith("pr"):
        return net(u * 6 - 3)
    u = (u - u.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / u.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    if m == "d3":
        return net(pixel_values=u).last_hidden_state[:, -196:]
    v = net.patch_embed(u)
    v = torch.cat((net.cls_token.expand(len(u), -1, -1), v), 1) + net.pos_embed
    return net.norm(net.blocks(v))[:, 1:]


def decode(head, v):
    z = (
        head(v)
        .reshape(-1, 14, 14, 16, 16)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, 1, 224, 224)
    )
    return F.interpolate(z, 128, mode="bilinear", align_corners=False)[:, 0]


def ap(a, y):
    a = a.ravel()
    y = y.ravel().astype(bool)
    assert y.any() and np.isfinite(a).all()
    s = np.argsort(-a, kind="stable")
    t = a[s]
    c = y[s].cumsum()
    last = np.r_[np.flatnonzero(t[1:] != t[:-1]), len(t) - 1]
    return float((np.diff(np.r_[0, c[last]]) * c[last] / (last + 1)).sum() / y.sum())


def rel(a, b):
    return float((a - b).norm() / b.norm())


def train(net, m, arm, seed, x, y, seq, steps, save, feat=None):
    mode = "full" if arm == "V" else "lora" if arm in ("A", "A0") else "head"
    net.requires_grad_(mode == "full")
    net.eval()
    torch.manual_seed(seed)
    if mode == "lora":
        hits = []
        for n, v in list(net.named_modules()):
            if isinstance(v, nn.Linear) and n.split(".")[-1] in (
                "qkv",
                "q_proj",
                "v_proj",
                "query",
                "value",
            ):
                setattr(
                    net.get_submodule(n.rsplit(".", 1)[0]), n.split(".")[-1], Low(v)
                )
                hits.append(n)
        assert len(hits) == (24 if m == "d3" else 12)
    net.cuda()
    torch.manual_seed(seed)
    head = nn.Linear(768, 256).cuda()
    with torch.no_grad():
        initial = decode(head, encode(net, x[:8], m))
        np.save(save.parent / "initial.npy", initial.cpu().numpy())
        init = dg(initial.cpu().numpy())
        hh = dg(head.weight.detach().cpu().numpy())
    pars = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": head.parameters()}, {"params": pars}], weight_decay=0.01
    )
    wt = ((1 - y.mean()) / y.mean()).sqrt()
    trace = []
    warm = 2 if steps == 32 else 13
    for i in range(steps):
        j = seq[i, :, 0]
        a, b = x[j], y[j]
        for col, dim in enumerate([-1, -2], 1):
            g = torch.tensor(seq[i, :, col], device="cuda", dtype=torch.bool)[
                :, None, None
            ]
            a = torch.where(g, a.flip(dim), a)
            b = torch.where(g, b.flip(dim), b)
        fac = (
            (i + 1) / warm
            if i < warm
            else 0.5 + 0.5 * math.cos(math.pi * (i + 1 - warm) / (steps - warm))
        )
        for r, lr in zip(
            opt.param_groups, [0.001, 0.0001 if mode == "full" else 0.0003]
        ):
            r["lr"] = lr * fac
        opt.zero_grad(set_to_none=True)
        if feat is None:
            v = encode(net, a, m)
        else:
            v = feat[(seq[i, :, 1] + 2 * seq[i, :, 2]) * len(x) + j]
            if i == 0:
                assert rel(v, encode(net, a, m)) < 1.0e-4
        z = decode(head, v)
        u = z.sigmoid()
        ls = 0.5 * (
            F.binary_cross_entropy_with_logits(z, b, pos_weight=wt)
            + 1
            - (2 * (u * b).sum() + 1) / (u.sum() + b.sum() + 1)
        )
        ls.backward()
        torch.nn.utils.clip_grad_norm_(
            list(head.parameters()) + pars, 1, error_if_nonfinite=True
        )
        opt.step()
        if i % 32 == 0 or i == steps - 1:
            trace.append([i, float(ls)])
    state = {
        "net": {
            n: p.detach().cpu() for n, p in net.named_parameters() if p.requires_grad
        },
        "head": {k: v.cpu() for k, v in head.state_dict().items()},
    }
    torch.save(state, save)
    return head, dict(
        head=hh,
        initial=init,
        params=sum(p.numel() for p in pars),
        trace=trace,
        fit=sha(save),
        order=dg(seq[:steps]),
    )


@torch.no_grad()
def features(net, x, m):
    return torch.cat([encode(net, z.cuda(), m) for z in x.split(8)])


@torch.no_grad()
def predict(net, head, x, m):
    return np.concatenate(
        [decode(head, encode(net, z.cuda(), m)).cpu().numpy() for z in x.split(8)]
    )


def module(m, j, k):
    return f"blocks.{j}.attn.qkv" if m == "momo" else f"layer.{j}.attention.{k}_proj"


@torch.no_grad()
def fold(base, m, delta, x):
    net = copy.deepcopy(base).cuda().eval()
    hooks = []
    for j in range(12):
        for k in "qv":
            mod = net.get_submodule(module(m, j, k))
            l, r = delta[str(j) + k]
            part = slice(0, 768) if k == "q" or m == "d3" else slice(1536, 2304)

            def add(layer, args, z, l=l.cuda(), r=r.cuda(), part=part):
                y = z.clone()
                y[..., part] += F.linear(F.linear(args[0], r), l)
                return y

            hooks.append(mod.register_forward_hook(add))
    v = encode(net, x[:8], m)
    for h in hooks:
        h.remove()
    for j in range(12):
        for k in "qv":
            mod = net.get_submodule(module(m, j, k))
            l, r = delta[str(j) + k]
            part = slice(0, 768) if k == "q" or m == "d3" else slice(1536, 2304)
            mod.weight[part].add_((l.double() @ r.double()).float().cuda())
    err = rel(encode(net, x[:8], m), v)
    assert err < 0.001, err
    return net, err


def basehash(net):
    return hashlib.sha256(
        b"".join(t.detach().cpu().numpy().tobytes() for t in net.parameters())
    ).hexdigest()


def main():
    global ROOT
    data, ROOT, outdir = map(Path, sys.argv[1:])
    outdir.mkdir(parents=True)
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(96001)
    base = pretrained("d3").cpu().eval()
    assert basehash(base) == pins["base"]
    print("base verified", torch.__version__, flush=True)
    r = np.random.RandomState(94001)
    ids = np.concatenate([r.permutation(192) for _ in range(11)])[:2048]
    seq = np.stack(
        [np.column_stack([v, r.randint(2, size=(8, 2))]) for v in ids.reshape(256, 8)]
    )
    experts = {}
    for b in ["lunar", "mercury", "ceres"]:
        f = arrays(data / (b + ".npz"))
        x = torch.tensor(f["x"][:, 0], device="cuda", dtype=torch.float32)
        y = torch.tensor(f["y"], device="cuda", dtype=torch.float32)
        p = outdir / b
        p.mkdir()
        net = copy.deepcopy(base)
        head, t = train(net, "d3", "A", 96001, x, y, seq, 256, p / "fit.pt")
        assert (
            t["order"] == pins["sourceorder"]
            and t["head"] == pins["head"]
            and t["params"] == 147456
        )
        out(p / "fit.json", t)
        print(b, t["trace"][-1], flush=True)
        experts[b] = torch.load(p / "fit.pt", weights_only=True, map_location="cpu")
        del net, head, x, y
        torch.cuda.empty_cache()
    ref = pins["target"]
    tr = ref["train"]
    held = ref["held"]
    st = ref["stats"]
    assert len(set(tr + held)) == 104 and len(tr) == 96 and len(held) == 8

    def norm(raw):
        return (
            (
                np.where(
                    raw == np.float32(133.35962), np.float32(st["fill"]), raw
                ).astype("d")
                - st["mu"]
            )
            / st["sd"]
        ).astype("f")

    f = arrays(data / "mola.npz")
    xx = norm(f["raw"])
    yy = f["y"][tr]
    assert (
        dg(yy) == ref["labels"]
        and dg(np.stack([xx[tr], np.zeros_like(xx[tr])], 1)) == ref["support"]
    )
    x = torch.tensor(xx[tr], device="cuda")
    y = torch.tensor(yy, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng([96001, 832])
    lst = []
    for j in range(22):
        t = min(96, 2048 - j * 96)
        ids = rng.permutation(96).astype("i8")[:t]
        bits = rng.integers(2, size=(96, 2), dtype="u1")[:t]
        lst.append(np.column_stack([ids, bits]))
    seq = np.concatenate(lst).reshape(256, 8, 3)
    assert dg(seq) == pins["order"]
    scores = {}
    deltas = {}
    for b, z in experts.items():
        d = {}
        for j in range(12):
            for k in "qv":
                key = module("d3", j, k)
                d[str(j) + k] = tuple(z["net"][key + "." + v + ".weight"] for v in "ba")
        deltas[b] = d
        net, err = fold(base, "d3", d, x)
        head = nn.Linear(768, 256)
        head.load_state_dict(z["head"])
        head.cuda()
        scores[b] = ap(predict(net, head, x, "d3"), yy)
        del head, net
    pick = max(scores, key=scores.get)
    print("selection", scores, pick, flush=True)
    avg = {
        k: (
            torch.cat([a[k][0] for a in deltas.values()], 1),
            (torch.cat([a[k][1] for a in deltas.values()]).double() / 3).float(),
        )
        for k in deltas[pick]
    }
    for arm in "WAV":
        p = outdir / arm
        p.mkdir()
        torch.manual_seed(96001)
        if arm == "V":
            net = pretrained("d3r")
            err = 0
        else:
            net, err = fold(base, "d3", avg if arm == "W" else deltas[pick], x)
        cache = (
            features(
                net, torch.cat([x, x.flip(-1), x.flip(-2), x.flip([-1, -2])]), "d3"
            )
            if arm == "W"
            else None
        )
        head, t = train(net, "d3", arm, 96001, x, y, seq, 256, p / "fit.pt", cache)
        assert t["head"] == pins["head"] and t["order"] == pins["order"]
        t.update(pick=pick, sourceAP=scores, fold=err)
        out(p / "fit.json", t)
        z = predict(net, head, torch.from_numpy(xx[held]), "d3")
        cut = policy(z, f["y"][held])["cut"]
        out(p / "lock.json", dict(cut=cut, fit=sha(p / "fit.json")))
        zz = predict(
            net, head, torch.from_numpy(norm(np.load(data / "query.npy"))), "d3"
        )
        assert np.isfinite(zz).all()
        np.savez_compressed(p / "maps.npz", west=np.packbits(zz >= cut, axis=-1)[None])
        out(p / "seal.json", dict(lock=sha(p / "lock.json"), maps=sha(p / "maps.npz")))
        print("sealed", arm, cut, flush=True)
        del head, net, cache
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
