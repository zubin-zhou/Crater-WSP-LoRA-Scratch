"""Host double-precision sufficient statistics, full 128-square output and exact bilinear adjoint."""

import numpy as np, torch, math


def bilinear():
    u = (np.arange(128, dtype=np.float64) + 0.5) / 4 - 0.5
    lo = np.floor(u).astype(int)
    b = u - lo
    v = np.zeros((128, 32))
    v[np.arange(128), lo.clip(0, 31)] += 1.0 - b
    v[np.arange(128), (lo + 1).clip(0, 31)] += b
    assert np.equal(v.sum(1), 1).all() and np.equal(v.sum(0), 4).all()
    return v


def gram(z, y, nw):
    d = z.shape[1]
    n = len(y)
    h = z.shape[-1]
    assert (
        nw.shape == (4, n)
        and z.shape == (4 * n, d, h, h)
        and y.shape == (n, 128, 128)
        and (d, h) in ((32, 128), (128, 32))
    )
    base = int(np.flatnonzero(nw.ravel())[0])
    a = z[base, :, 0, 0].cpu().numpy().astype("d")
    target = y.cpu().numpy().astype("d")
    ys = np.concatenate(
        [target, target[:, :, ::-1], target[:, ::-1], target[:, ::-1, ::-1]]
    )
    assert np.isin(target, [0.0, 1.0]).all()
    g = np.zeros((d + 2, d + 2), "d")
    if h == 32:
        V = bilinear()
        B = V.T @ V
        assert np.all(B.sum(1) == 4)
    for j in range(0, len(z), 8):
        x = z[j : j + 8].cpu().numpy().astype("d")
        x -= a[None, :, None, None]
        t = ys[j : j + 8]
        m = nw.ravel()[j : j + 8, None, None, None]
        if h == 32:
            # <V X V',V Z V'> = <X,B Z B>, <V X V',Y> = <X,V'YV>.
            w = (B @ x @ B) * m
            v = V.T @ t @ V
        else:
            w = x * m
            v = t
        s = x.transpose(1, 0, 2, 3).reshape(d, -1)
        u = w.transpose(1, 0, 2, 3).reshape(d, -1)
        g[:d, :d] += s @ u.T
        g[:d, d] += s @ (v * m[:, 0]).reshape(-1)
        g[:d, d + 1] += u.sum(1)
    g[d, :d] = g[:d, d]
    g[d + 1, :d] = g[:d, d + 1]
    g[d, d] = g[d, d + 1] = g[d + 1, d] = np.dot(nw.sum(0), target.sum((1, 2)))
    g[d + 1, d + 1] = nw.sum() * 16384
    assert np.isfinite(g).all() and np.max(abs(g - g.T)) <= 1.0e-11 * max(
        1.0, abs(g).max()
    )
    count = nw.sum(axis=0)
    total = int(nw.sum())
    assert nw.dtype == np.int64 and np.all(nw >= 0) and total > 0
    assert count.max() == (total + n - 1) // n and count.min() == total // n
    assert int(np.sum(count == total // n)) == n - total % n
    assert g[-2, -2] == sum(
        int(np.count_nonzero(target[i])) * int(count[i]) for i in range(n)
    )
    assert g[-1, -1] == total * target.shape[1] * target.shape[2]
    if total == 32 * n:
        assert np.all(count == 32) and g[-2, -2] == 32 * target.sum()
    return (g + g.T) * 0.5, a


def verify(exposures=(32,) * 8):
    import torch.nn.functional as F

    u = np.random.default_rng(5050)
    checks = {}
    for h, d in [(128, 32), (32, 128)]:
        z = torch.from_numpy(u.standard_normal((32, d, h, h), dtype="f"))
        z[:, 1] = 1.0
        z[:, 2] = 0.0
        y = torch.from_numpy((u.random((8, 128, 128)) < 0.08).astype("f"))
        nw = np.array([u.multinomial(t, [0.25] * 4) for t in exposures]).T
        g, a = gram(z, y, nw)
        alt = np.zeros_like(g)
        for j, k in enumerate(nw.ravel()):
            q = z[j : j + 1].double()
            if h == 32:
                q = F.interpolate(
                    q, scale_factor=4.0, mode="bilinear", align_corners=False
                )
            b = y[j % 8].numpy()
            if j // 8 & 1:
                b = b[:, ::-1]
            if j // 8 & 2:
                b = b[::-1, :]
            t = np.vstack(
                (
                    q[0].reshape(d, -1).numpy() - a[:, None],
                    b.reshape(1, -1),
                    np.ones((1, 16384)),
                )
            )
            alt += k * (t @ t.T)
        delta = float(abs(alt - g).max() / max(1.0, abs(g).max()))
        assert delta < 2e-12 and np.allclose(alt, g, rtol=1.0e-10, atol=2.0e-7)
        checks[str(h)] = delta
    return checks


def checked():
    out = {}
    for v in (
        (32,) * 8,
        (192,) * 8,
        (6, 6, 5, 5, 6, 5, 5, 5),
        (5, 5, 5, 6, 5, 6, 5, 6),
    ):
        out[str(v)] = verify(v)
    return out


if __name__ == "__main__":
    print(checked())
