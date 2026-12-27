"""Weighted sufficient statistics on existing feature maps. Integer exposure matches the original schedule."""

import torch, numpy as np, math
import torch.nn.functional as F

alpha = 0.001


def exposures(seq, n):
    k = np.zeros((4, n), dtype=np.int64)
    for ids, flips in seq:
        assert len(ids) == 8 and flips.shape == (8, 2)
        assert ((flips == 0) | (flips == 1)).all()
        for i, (u, v) in zip(ids, flips):
            assert 0 <= int(i) < n
            k[int(u) + 2 * int(v), int(i)] += 1
    assert k.sum() == 8 * len(seq) and (k.sum(0) > 0).all()
    return k


def expand(z):
    if z.shape[1] == 32:
        assert z.shape[-2:] == (128, 128)
        return z.double()
    assert z.shape[1:] == (128, 32, 32)
    return F.interpolate(
        z.double(), scale_factor=4.0, mode="bilinear", align_corners=False
    )


@torch.no_grad()
def gram(z, y, nw):
    # Include target and intercept. Shift channels by one exposed pixel before forming moments.
    d = z.shape[1]
    n = len(y)
    assert (
        nw.shape == (4, n)
        and len(z) == 4 * n
        and n % 8 == 0
        and y.shape[1:] == (128, 128)
    )
    site = int(np.flatnonzero(nw.ravel())[0])
    a = z[site, :, 0, 0].double().clone()
    gram0 = z.new_zeros((d + 2, d + 2), dtype=torch.float64)
    ys = torch.cat([y, y.flip(-1), y.flip(-2), y.flip((-1, -2))])
    k = torch.from_numpy(nw.ravel()).to(z.device, dtype=torch.float64)
    for j in range(0, len(z), 8):
        x = expand(z[j : j + 8])
        x.sub_(a[None, :, None, None])
        u = ys[j : j + 8, None].double()
        data = (
            torch.cat((x, u, torch.ones_like(u)), dim=1)
            .transpose(0, 1)
            .contiguous()
            .view(d + 2, -1)
        )
        gram0.addmm_(
            data,
            (data.view(d + 2, 8, -1) * k[None, j : j + 8, None]).reshape(d + 2, -1).T,
        )
        del x, u, data
    g = gram0.cpu().numpy()
    assert np.allclose(g, g.T, atol=1.0e-9, rtol=1.0e-10) or np.max(
        abs(g - g.T)
    ) <= 1.0e-11 * max(1.0, abs(g).max())
    g = (g + g.T) * 0.5
    assert g[-1, -1] == nw.sum() * 16384 and g[-1, -2] == g[-2, -2] == np.dot(
        nw.sum(0), y.sum((1, 2)).cpu().numpy()
    )
    return g, a.cpu().numpy()


def solve(g, ref):
    d = len(ref)
    assert g.shape == (d + 2, d + 2) and np.isfinite(g).all() and np.isfinite(ref).all()
    w = g / g[-1, -1]
    c = w[:-1, -1]
    s = w[:-1, :-1] - np.outer(c, c)
    mean = ref + c[:-1]
    active = np.diag(s)[:-1] > 0
    assert np.array_equal(active, np.diag(g)[:-2] > 0)
    idx = np.flatnonzero(active)
    std = np.sqrt(s[idx, idx])
    v = np.zeros(d, dtype=np.float64)
    if len(idx):
        mat = s[np.ix_(idx, idx)] / std[:, None] / std[None, :] + alpha * np.eye(
            len(idx)
        )
        rhs = s[idx, -1] / std
        sol = np.linalg.solve(mat, rhs)
        res = np.max(abs(mat @ sol - rhs))
        v[idx] = sol / std
    else:
        res = 0.0
        sol = np.zeros(0)
    intercept = c[-1] - v @ mean
    mse = float(s[-1, -1] - 2 * v @ s[:-1, -1] + v @ s[:-1, :-1] @ v)
    objective = mse + alpha * float(sol @ sol)
    assert mse >= -1.0e-8 and objective <= s[-1, -1] + 1.0e-8 and res < 1.0e-9
    assert np.isfinite(v).all() and math.isfinite(intercept)
    return (
        v,
        float(intercept),
        dict(
            active=len(idx),
            residual=float(res),
            mse=mse,
            objective=objective,
            stdlo=float(min(std)) if len(idx) else 0.0,
            stdhi=float(max(std)) if len(idx) else 0.0,
            slope=float(np.linalg.norm(sol)),
            mean=float(c[-1]),
        ),
    )


@torch.no_grad()
def assign(m, v, b):
    assert m.head.weight.numel() == len(v) and m.head.bias.numel() == 1
    m.head.weight.copy_(torch.as_tensor(v).view(1, -1, 1, 1))
    m.head.bias.fill_(b)
    assert torch.isfinite(m.head.weight).all() and torch.isfinite(m.head.bias).all()


@torch.no_grad()
def deployed(z, v, b, score):
    w = torch.as_tensor(v, device=z.device, dtype=torch.float64).view(1, -1, 1, 1)
    stats = []
    for chunk, y in zip(z.split(8), score.split(8)):
        raw = expand(chunk)
        analytical = (w * raw).sum(1) + b
        err = (analytical - y.double()).abs()
        denom = (w.abs() * raw.abs()).sum(1) + abs(b) + 1.0
        stats.append(torch.stack((err.max(), (err / denom).max())))
        del raw, analytical, err, denom
    ab, rel = torch.stack(stats).max(0).values.cpu().tolist()
    assert (
        len(z) == len(score) == 8 * len(stats) and rel <= 2.0e-4 and math.isfinite(ab)
    )
    return dict(maxerr=ab, bound=rel, rows=len(z) * 16384)
