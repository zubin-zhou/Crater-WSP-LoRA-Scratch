import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import os, sys, json, hashlib, math, copy, random, time
import torch, numpy as np
from torch import nn
import torch.nn.functional as F


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


from types import SimpleNamespace
import unet, model, layout96 as cfg, gram65 as hm, ridge43 as rr

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
assert torch.are_deterministic_algorithms_enabled()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f, v):
    f.write_text(json.dumps(v, allow_nan=False, indent=2))


def dg(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


digest = dg


def check():
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required")


def renorm(m, x):
    assert len(x) % 8 == 0
    n = copy.deepcopy(m).cuda().requires_grad_(False).eval()
    start = sync()
    M = []
    for u in n.modules():
        if isinstance(u, torch.nn.BatchNorm2d):
            u.train()
            u.reset_running_stats()
            u.momentum = None
            M.append(u)
    assert M
    for b in x.split(8):
        y = n(b)
        assert torch.isfinite(y).all()
    assert all(
        (
            q.num_batches_tracked.item() == len(x) // 8 and q.running_var.min() >= 0
            for q in M
        )
    )
    for u, v in zip(n.parameters(), m.parameters()):
        assert torch.equal(u.cpu(), v.cpu())
    return (n.eval(), sync() - start)


r = SimpleNamespace(
    mt=unet,
    train=unet,
    tr=model,
    redit=SimpleNamespace(renorm=renorm),
    TAG={"SV": "SV", "L": "adaptbnS"},
)


def statehash(m, head):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        if k.startswith("head.") == head:
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def net(a, state=None):
    m = r.tr.network(a)
    if state is not None:
        m.load_state_dict(state, strict=True)
    return m.eval()


def feature(m, x, a):
    if a == "U":
        stack = []
        for j, layer in enumerate(m.enc):
            if j:
                x = F.max_pool2d(x, 2)
            x = layer(x)
            stack.append(x)
        for j, layer in enumerate(m.dec):
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, stack[2 - j]], 1))
        return x
    assert a == "R"
    x = m.enc[0](x)
    x = m.enc[1](F.max_pool2d(x, 2))
    x = x + m.enc[2](x)
    x = m.enc[3](F.max_pool2d(x, 2))
    for z in m.enc[4:]:
        x = x + z(x)
    return x


def endhead(m, x, a):
    y = m.head(x)
    if a == "R":
        y = F.interpolate(y, scale_factor=4.0, mode="bilinear", align_corners=False)
    return y[:, 0]


def flipped(x, k):
    if k & 1:
        x = x.flip(-1)
    if k & 2:
        x = x.flip(-2)
    return x


@torch.no_grad()
def cache(m, x, a):
    n = len(x)
    shape = (32, 128, 128) if a == "U" else (128, 32, 32)
    buf = x.new_empty((4 * n,) + shape)
    for k in range(4):
        for j in range(0, n, 8):
            z = feature(m, flipped(x[j : j + 8], k), a)
            buf[k * n + j : k * n + j + 8].copy_(z)
    return buf


def policy(z, t):
    assert z.dtype == np.float32 and z.shape == t.shape and np.isfinite(z).all()
    assert z.size % 64 == 0 and np.max(np.abs(z)) < 1000000000000.0
    hit = t.astype(bool, copy=False)
    step = z.size // 64
    s = np.sort(z, axis=None)
    ends = np.empty(65, dtype="f4")
    ends[0] = -1e20
    ends[64] = 1e20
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


def sequence(seed, n, count):
    (seq, _) = r.mt.order(seed, n, math.ceil(count * 8 / n))
    seq = seq[:count]
    assert len(seq) == count
    return seq


def checked_order(seq, n):
    h = hashlib.sha256()
    for j in range(0, len(seq), n // 8):
        block = seq[j : j + n // 8]
        ids = np.concatenate([i for (i, _) in block])
        sign = np.concatenate([u for (_, u) in block])
        assert (
            len(ids) == len(np.unique(ids))
            and min(ids) >= 0
            and (max(ids) < n)
            and (sign.shape == (len(ids), 2))
        )
        h.update(ids.tobytes())
        h.update(sign.tobytes())
    cnt = rr.exposures(seq, n)
    s = len(seq) * 8
    assert int(cnt.sum(0).min()) == s // n and int(cnt.sum(0).max()) == math.ceil(s / n)
    return (h.hexdigest(), cnt)


def full_hash(m):
    return r.tr.digest_state(m)


def spectral(g, a, w, b):
    z = g / g[-1, -1]
    u = z[:-1, -1]
    c = z[:-1, :-1] - np.outer(u, u)
    good = np.flatnonzero(np.diag(c)[:-1] > 0.0)
    s = np.sqrt(c[good, good])
    v = c[np.ix_(good, good)] / np.outer(s, s)
    (e, U) = np.linalg.eigh(v)
    alt = U @ (U.T @ (c[good, -1] / s) / (e + 0.001))
    assert len(s) > 0 and np.max(abs(w[good] * s - alt)) < 1e-06
    bias = u[-1] - (u[:-1] + a) @ w
    assert abs(b - bias) < 1e-08
    return float(np.max(abs(w[good] * s - alt)))


def fresh(g):
    r.train.seedall(g["seed"])
    return net(g["arch"])


@torch.no_grad()
def combine(models):
    if not models:
        return None
    if len(models) == 1:
        return models[0]
    assert len(models) == 3
    z = copy.deepcopy(models[0]).eval()
    values = [m.state_dict() for m in models]
    for name, v in z.state_dict().items():
        xs = [q[name] for q in values]
        if v.is_floating_point():
            v.copy_((xs[0].double() + xs[1].double() + xs[2].double()) / 3)
        else:
            assert all((torch.equal(v, x) for x in xs))
    return z


@torch.no_grad()
def analytic(g, k, obs, y, models, train):
    a = g["arch"]
    n = len(y)
    count = 256
    assert (k, len(models)) in [("B", 1), ("W", 3)]
    torch.cuda.reset_peak_memory_stats()
    cpu = time.process_time()
    start = sync()
    orig = combine(models)
    e = sync()
    t = obs.cuda()
    x = t[train]
    target = y.cuda()
    seq = sequence(g["seed"], n, count)
    nw = rr.exposures(seq, n)
    s = sync()
    (m, _) = r.redit.renorm(orig, t)
    m = m.requires_grad_(False).eval().cuda()
    bn = sync()
    z = cache(m, x, a)
    c = sync()
    (gram, ref) = hm.gram(z, target, nw)
    a0 = sync()
    (w, b, opt) = rr.solve(gram, ref)
    rr.assign(m, w, b)
    b0 = sync()
    scores = torch.cat([m(x1) for x1 in x.split(8)])
    buf = scores.cpu().numpy()
    th = policy(buf, y.numpy())
    m.cpu()
    ready = sync()
    cpu = time.process_time() - cpu
    peak = torch.cuda.max_memory_allocated() / 2**20
    assert all((not z0.training for z0 in m.modules())) and all(
        (not q.requires_grad for q in m.parameters())
    )
    view = orig.state_dict()
    for j, v in m.state_dict().items():
        if j.endswith("num_batches_tracked"):
            assert int(v) == 24
        elif not j.endswith(("running_mean", "running_var")) and (
            not j.startswith("head.")
        ):
            assert torch.equal(view[j], v)
    assert not torch.count_nonzero(m.enc[0][0].weight[:, 1])
    assert (
        torch.equal(m.head.weight.flatten(), torch.from_numpy(w.astype("f")))
        and np.float32(b) == m.head.bias.item()
    )
    assert len(scores) == n
    pad = -n % 8
    visible = rr.deployed(
        torch.cat([z[:n], z[:pad]]), w, b, torch.cat([scores, scores[:pad]])
    )
    assert visible["bound"] <= 0.0002
    err = spectral(gram, ref, w, b)
    (identity, check) = checked_order(seq, n)
    assert np.array_equal(nw, check)
    row = dict(
        step=count,
        elapsed=ready - start,
        update=b0 - start,
        delivery=ready - b0,
        theta=th,
        logits=digest(buf),
        probe=digest(buf[:8]),
        error=err,
    )
    values = dict(g=gram, a=ref, v=w, b=np.asarray(b), nw=nw)
    info = dict(
        kind=k,
        n=n,
        steps=count,
        order=identity,
        counts=dg(nw),
        initial=full_hash(orig),
        body=statehash(m, False),
        setup=s - e + (e - start if k == "B" else 0.0),
        edit=e - start if k == "W" else 0.0,
        renorm=bn - s,
        cache=c - bn,
        moments=a0 - c,
        solve=b0 - a0,
        cpu=cpu,
        peak=peak,
        total=ready - start,
        quality=opt,
        deploy=visible,
        params=len(w) + 1,
        active=len(w) + 1,
        trace=[row],
    )
    assert (
        abs(
            sum(
                (
                    info[t]
                    for t in ["setup", "edit", "renorm", "cache", "moments", "solve"]
                )
            )
            - row["update"]
        )
        < 1e-06
    )
    return (info, {count: m}, values)


@torch.no_grad()
def snapshot(m, token, x, y):
    q = copy.deepcopy(m).eval()
    before = q(x[:8])
    q = r.tr.collapse(q, token)
    z = torch.cat([q(u) for u in x.split(8)])
    err = float(abs(z[:8] - before).max())
    buf = z.cpu().numpy()
    th = policy(buf, y.numpy())
    q.cpu()
    return (q, th, buf, err)


def gradient(g, k, obs, y, models, smoke=False):
    a = g["arch"]
    n = len(y)
    mode = {"V": "SV", "L": "L", "T": "T", "G": "L", "E": "L", "K": "L"}[k]
    cut = k in "KE"
    seq_len = 512 if smoke == "L" else 256
    assert (
        mode in ("L", "T", "SV")
        and bool(models) == (mode == "L")
        and (len(models) == (3 if k in "EG" else 1 if k in "KL" else 0))
    )
    marks = [seq_len]
    torch.cuda.reset_peak_memory_stats()
    cpu = time.process_time()
    start = sync()
    source = combine(models)
    merged = sync()
    fee = merged - start if len(models) > 1 else 0.0
    seq = sequence(g["seed"], n, seq_len)
    x = obs[:n].cuda().clone()
    x[:, 1] = 0.0
    truth = y.cuda().float()
    r.train.seedall(g["seed"])
    seed = net(a)
    m = copy.deepcopy(source).requires_grad_(True) if source is not None else seed
    token = r.TAG[mode]
    m = r.tr.patch(m, token).cuda()
    if mode == "SV":
        K = m.enc[0][0].K
        assert torch.equal(K.sum((1, 2)), torch.zeros(32, device=K.device))
        assert torch.all(K.square().sum((1, 2)) == 2)
    if cut:
        for j in [0, 3]:
            u = m.enc[0][j]
            assert isinstance(u, r.tr.Adapter)
            m.enc[0][j] = u.m.requires_grad_(False)
    scales = [1.0]
    free = smoke in ("S", "J", "K", "Z", "U")
    if free:
        m.eval()
        with torch.no_grad():
            block = m.enc[0]
            before = m(x[:8])
            scales = [
                1.0,
                math.sqrt(2 / 9),
                math.sqrt(float(block[3].M.float().mean())),
            ]
            if smoke == "U":
                scales = [1.0, 1.0, 1.0]
            if smoke == "J":
                scales[2] = 1.0
            if smoke == "K":
                scales[1] = 1.0
            for j in (0, 3):
                if j == 3 and smoke == "J" or (j == 0 and smoke == "K"):
                    continue
                u = block[j].weight()
                q = nn.Conv2d(u.size(1), u.size(0), 3, padding=1, bias=False).cuda()
                q.weight.copy_(u)
                block[j] = q
            assert float(abs(m(x[:8]) - before).max()) < 1e-05
        token = "scratch"
    trainable = [v for v in m.parameters() if v.requires_grad]
    params = sum((z.numel() for z in trainable))
    r.mt.batchmode(m, "adaptbn")
    bn = [v for v in m.modules() if isinstance(v, torch.nn.BatchNorm2d)]
    counts = [int(v.num_batches_tracked) for v in bn]
    op = torch.optim.AdamW(trainable, lr=0.001, weight_decay=0.01, foreach=True)
    if free:
        a0 = next(block[0].parameters())
        b0 = next(block[3].parameters())
        rest = [v for v in trainable if v is not a0 and v is not b0]
        op = torch.optim.AdamW(
            [
                dict(params=z, weight_decay=0.01 / h)
                for (z, h) in zip([rest, [a0], [b0]], scales)
            ],
            lr=0.001,
            foreach=True,
        )
    rand = np.random.RandomState(g["seed"])
    warmup = max(1, round(0.05 * seq_len))
    raw = y.numpy()
    wp = math.sqrt(float((raw == 0).sum()) / float((raw == 1).sum()))
    wt = x.new_tensor(wp)
    first = sync()
    last = first
    states = {}
    trace = []
    outputs = {}
    spy = []
    for step, (ids, choice) in enumerate(seq, 1):
        ii = torch.as_tensor(ids, device=x.device)
        inp = x[ii]
        target = truth[ii]
        for j, axis in enumerate([-1, -2]):
            flag = torch.as_tensor(choice[:, j], device=x.device, dtype=torch.bool)[
                :, None, None
            ]
            target = torch.where(flag, target.flip(axis), target)
            inp = torch.where(flag[:, None], inp.flip(axis), inp)
        lr = 0.001 * (
            step / warmup
            if step <= warmup
            else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (seq_len - warmup)))
        )
        if smoke == "R":
            flag = torch.as_tensor(rand.rand(8) < 0.5, device=x.device)[:, None, None]
            inp = torch.where(flag[:, None], inp.transpose(-1, -2), inp)
            target = torch.where(flag, target.transpose(-1, -2), target)
        for group, h in zip(op.param_groups, scales):
            group["lr"] = lr * h
        op.zero_grad(set_to_none=True)
        logits = m(inp)
        loss = 0.5 * F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=wt
        ) + 0.5 * r.mt.dice_loss(logits, target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, foreach=True)
        op.step()
        spy.append(torch.stack([loss.detach(), norm.detach()]))
        if smoke == "Z":
            with torch.no_grad():
                a0.sub_(a0.mean((2, 3), keepdim=True))
        if step in marks:
            tick = sync()
            if free:
                block[1] = block[1].b
                if smoke in ("J", "K"):
                    j = 3 if smoke == "J" else 0
                    with torch.no_grad():
                        u = block[j].weight()
                        q = nn.Conv2d(
                            u.size(1), u.size(0), 3, padding=1, bias=False
                        ).cuda()
                        q.weight.copy_(u)
                        block[j] = q
            (mod, theta, out, err) = snapshot(m, token, x, y)
            states[step] = mod
            outputs[step] = out
            now = sync()
            trace.append(
                dict(
                    step=step,
                    elapsed=now - start,
                    update=tick - last,
                    delivery=now - tick,
                    theta=theta,
                    rate=lr,
                    error=err,
                )
            )
            last = now
    cpu = time.process_time() - cpu
    peak = torch.cuda.max_memory_allocated() / 2**20
    assert lr == 0.0 and torch.isfinite(torch.stack(spy)).all()
    assert bn and all(
        (
            v.training and int(v.num_batches_tracked) == c + seq_len
            for (v, c) in zip(bn, counts)
        )
    )
    if free:
        return (
            dict(order=checked_order(seq, n)[0], initial=full_hash(fresh(g))),
            states,
            None,
        )
    assert params == r.tr.count(m, token)[0]
    active = params if cut else r.tr.count(m, token)[1]
    if mode == "L":
        adapters = [z for z in m.modules() if isinstance(z, r.tr.Adapter)]
        assert len(adapters) == 2 * (len(r.tr.blocks(m)) - int(cut))
        assert all((q.down.shape[0] == q.up.shape[1] == 4 for q in adapters))
        assert not any((q.requires_grad for v in bn for q in v.parameters()))
    initial = full_hash(source if source is not None else fresh(g))
    assert list(states) == marks and set(outputs) == set(marks)
    for row in trace:
        z0 = outputs.pop(row["step"])
        u = states[row["step"]]
        assert row["error"] < 0.0001 and (not u.enc[0][0].weight[:, 1].count_nonzero())
        row.update(logits=digest(z0), probe=digest(z0[:8]))
        if cut:
            for j in (0, 3):
                assert torch.equal(u.enc[0][j].weight, source.enc[0][j].weight)
        if mode == "SV":
            z = u.enc[0][0].weight[:, 0].detach().cpu()
            assert torch.equal(z, z[:, 1, 1, None, None] * m.enc[0][0].K.cpu())
            assert torch.allclose(z.sum((1, 2)), 0 * z[:, 1, 1])
    (order, nw) = checked_order(seq, n)
    assert (
        abs(
            first
            - start
            + sum((e["update"] + e["delivery"] for e in trace))
            - (last - start)
        )
        < 1e-06
    )
    info = dict(
        kind=k,
        n=n,
        steps=seq_len,
        order=order,
        counts=dg(nw),
        initial=initial,
        setup=first - start - fee,
        edit=fee,
        renorm=0.0,
        weight=wp,
        cache=0.0,
        moments=0.0,
        solve=0.0,
        trace=trace,
        total=last - start,
        cpu=cpu,
        peak=peak,
        params=params,
        active=active,
        sample=[
            [j + 1, float(spy[j][0]), float(spy[j][1])]
            for j in (0, seq_len // 2 - 1, seq_len - 1)
        ],
    )
    return (info, states, None)


def ap(a, y):
    a = a.ravel()
    y = y.ravel().astype(bool)
    ix = np.argsort(-a, kind="stable")
    s = a[ix]
    c = np.cumsum(y[ix])
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    return float(np.sum(np.diff(np.r_[0, c[last]]) * c[last] / (last + 1)) / y.sum())


def clean(raw, mean=None):
    mask = raw == np.float32(133.35962)
    assert mask.any() and np.array_equal(
        mask, np.abs(raw * 12 - np.rint(raw * 12)) > 0.001
    )
    if mean is None:
        mean = raw[~mask].mean(dtype="d")
    return (
        np.where(mask, np.float32(mean), raw).astype("d"),
        float(mean),
        int(mask.sum()),
    )


@torch.no_grad()
def logits(m, x):
    z = torch.cat([m.eval().cuda()(u.cuda()) for u in x.split(8)]).cpu().numpy()
    m.cpu()
    assert np.isfinite(z).all()
    return z


def inputs(g):
    with np.load(DATA / (g["target"] + ".npz")) as a:
        u = torch.from_numpy(a["x"][g["perm"]])
        u[:, 1] = 0
        stats = dict(mu=float(a["mu"]), sd=float(a["sd"]))
        if g["target"] == "mola":
            raw = a["raw"][g["perm"]]
            x, mean, c = clean(raw)
            stats = dict(mu=float(x.mean()), sd=float(x.std()), fill=mean, missing=c)
            u[:, 0] = torch.from_numpy((x - x.mean()) / x.std())
        return u, stats


def getlabels(g, m, z):
    with np.load(DATA / (g["target"] + ".npz")) as a:
        return torch.from_numpy(a["y"][m[:z]])


def getdonor(g, t):
    return net(
        "U", torch.load(OUT / (t + ".pt"), map_location="cpu", weights_only=True)
    )


def run(n, g, N, p):
    t = g["target"]
    v = g["product"]
    m = g["perm"]
    mech = N == 0

    tag = n.rsplit("_", 1)[0]
    full, stats = inputs(g)
    ix = (
        list(range(24))
        if mech
        else (list(range(128, 192)) + list(range(32, 64)))[: 3 * N // 4]
    )
    cal = list(range(24, 32)) if mech else list(range(104, 112))
    assert len(set(ix + cal)) == len(ix) + 8
    x = full[ix]
    y = getlabels(g, [m[i] for i in ix], len(ix))
    result = dict(
        name=n,
        stats=stats,
        train=[m[i] for i in ix],
        support=dg(x.numpy()),
        labels=dg(y.numpy()),
        ref="",
    )
    states = {}
    saved = {}
    old = {}
    if not mech:
        models = {u: getdonor(g, u) for u in cfg.sources(t)}
        aps = {k: ap(logits(z, x), y.numpy()) for k, z in models.items()}
        pick = max(aps, key=aps.get)
        result.update(ref=pick, aps=aps)
        records = {}
        for k in "ABWV":
            check()
            r.train.seedall(g["seed"])
            z = (
                []
                if k == "V"
                else list(models.values())
                if k == "W"
                else [models[pick]]
            )
            info, st, _ = (
                analytic(g, k, full, y, z, ix)
                if k in "BW"
                else gradient(g, "L" if k == "A" else "V", x, y, z)
            )
            states[k] = st[256].cpu().eval()
            records[k] = dict(order=info["order"], initial=info["initial"])
        assert (
            len({a["order"] for a in records.values()}) == 1
            and records["A"]["initial"] == records["B"]["initial"]
        )
        result["records"] = records
    for k, z in states.items():
        if True:
            f = p / (k + ".pt")
            torch.save(z.state_dict(), f)
            saved[k] = sha(f)
    keys = "".join(states)
    result.update(keys=keys, old=old, files=saved)
    write(p / "fit.json", result)
    sizes = [8]
    u = full[cal[: max(sizes)]]
    yy = getlabels(g, [m[i] for i in cal], len(u)).numpy()
    assert yy[:8].sum()
    cuts = {}
    scores = {}
    metrics = {}
    for k, z in states.items():
        check()
        xx = u
        s = logits(z, xx)
        scores[k] = ap(s[:8], yy[:8])
        cuts[k] = [
            float(policy(s[:j], yy[:j])["cut"]) if yy[:j].sum() else 1.0e20
            for j in sizes
        ]
    a = full[:, 0].double()
    ratio = float(a.mean((1, 2)).var(unbiased=False) / a.var(unbiased=False))
    write(
        p / "lock.json",
        dict(
            fit=sha(p / "fit.json"),
            held=[m[i] for i in cal[: len(u)]],
            cuts=cuts,
            ap=scores,
            sizes=sizes,
            metrics=metrics,
            ratio=ratio,
        ),
    )
    raw = np.load(DATA / "query.npy")
    if "fill" in stats:
        raw = clean(raw, stats["fill"])[0]
    arr = torch.zeros((len(raw), 2, 128, 128))
    arr[:, 0] = torch.from_numpy((raw.astype("d") - stats["mu"]) / stats["sd"])
    out = {}
    for k, z in states.items():
        check()
        s = logits(z, arr)
        out[k] = np.stack([np.packbits(s >= c, axis=-1) for c in cuts[k]])
    np.savez_compressed(p / "masks.npz", **out)
    write(
        p / "seal.json",
        dict(lock=sha(p / "lock.json"), masks=sha(p / "masks.npz"), job="pilot"),
    )


if __name__ == "__main__":
    DATA = Path(sys.argv[1])
    OUT = Path(sys.argv[2])
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose exactly one CUDA or ROCm device.")
    # Site schedulers can opt into a bus check without a vendor library dependency.
    expected = os.environ.get("AI4PS_EXPECTED_BUS")
    if expected:
        import ctypes

        hip = ctypes.CDLL(os.environ["AI4PS_HIP_LIBRARY"])
        buf = ctypes.create_string_buffer(64)
        if (
            hip.hipDeviceGetPCIBusId(buf, 64, 0) != 0
            or buf.value.decode().lower() != expected.lower()
        ):
            raise RuntimeError("Unexpected accelerator bus")
    OUT.mkdir(exist_ok=False)
    print(torch.__version__, torch.cuda.get_device_name(0))
    check()
    if len(sys.argv) > 3 and sys.argv[3] == "target":
        import shutil

        for t in cfg.sources("mola"):
            shutil.copyfile(Path(sys.argv[4]) / (t + ".pt"), OUT / (t + ".pt"))
    for t in (
        [] if len(sys.argv) > 3 and sys.argv[3] == "target" else cfg.sources("mola")
    ):
        g = cfg.layout94.schedule()[t + "_U0PC"]
        x, stats = inputs(g)
        y = getlabels(g, g["perm"], 192)
        info, st, _ = gradient(g, "V", x, y, [])
        m = st[256].cpu()
        torch.save(m.state_dict(), OUT / (t + ".pt"))
        write(OUT / (t + ".json"), dict(state=full_hash(m), training=info))
        print("donor", t, full_hash(m), flush=True)
        del st, m
        check()
    if len(sys.argv) > 3 and sys.argv[3] == "donors":
        sys.exit(0)
    run("mola_U0PA_128", cfg.schedule()["mola_U0PA"], 128, OUT)
    hashes = {}
    for f in sorted(OUT.glob("*.pt")):
        h = hashlib.sha256()
        for key, val in torch.load(f, map_location="cpu", weights_only=True).items():
            h.update(key.encode())
            h.update(val.contiguous().numpy().tobytes())
        hashes[f.stem] = h.hexdigest()
    write(OUT / "states.json", hashes)
    print("sealed", sha(OUT / "masks.npz"))
