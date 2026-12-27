from pathlib import Path
import os, sys, json, hashlib, math, copy, random, time
import torch, numpy as np
from torch import nn
import torch.nn.functional as F


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


OFF = np.array([(i, j) for i in [-1, 0, 1] for j in [-1, 0, 1]])
TRIO = ("lunar", "mola", "mercury")


def anchors(w):
    d = OFF[w != 0.0]
    if not len(d):
        return np.arange(9, dtype=int)
    ok = np.all(
        (OFF[:, None, :] + d[None] >= np.minimum(0, OFF)[:, None])
        & (OFF[:, None, :] + d[None] <= np.maximum(0, OFF)[:, None]),
        (1, 2),
    )
    return np.flatnonzero(ok)


def scaffold(f):
    d = 2 if f in TRIO else 7
    K = np.zeros((32, 3, 3), dtype="f")
    M = np.zeros_like(K)
    R = np.ones((32, 128, 128), dtype="f")
    off = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for j in range(32):
        if j >= 16 and d > 2:
            M[j] = 1.0
            continue
        (u, v) = off[j // 2 % 8] if j < 16 else off[(j - 16) // 2 % 4]
        K[j, 1, 1] = 1.0
        K[j, 1 - u, 1 - v] = -1.0
        ind = anchors(K[j].flatten())
        M[j].reshape(-1)[ind] = 1.0
        if u != 0:
            R[j, 0 if u > 0 else -1, :] = 0.0
        if v != 0:
            R[j, :, 0 if v > 0 else -1] = 0.0
        assert R[j].sum() == (128 - abs(u)) * (128 - abs(v))
    assert np.all(K.sum((1, 2)) == 0.0) and np.all(M.sum((1, 2)) > 0)
    return [torch.from_numpy(o) for o in [K, M, R]]


class First(nn.Module):
    def __init__(self, f, layer, K):
        super().__init__()
        j = hcol(f)
        k = kcol(f)
        self.w = layer.weight
        self.register_buffer("K", K)
        free = torch.ones_like(self.w)
        free[:, [k, j]] = 0.0
        self.register_buffer("free", free)
        self.register_buffer(
            "select",
            F.one_hot(torch.tensor(j), self.w.size(1)).float()[None, :, None, None],
        )
        self.j = j
        with torch.no_grad():
            c = self.w[:, j, 1, 1]
            c.copy_(c.abs() * (1.0 - 2.0 * (torch.arange(32) % 2)))

    def weight(self):
        q = self.K * self.w[:, self.j, 1, 1, None, None]
        return self.w * self.free + self.select * q[:, None]

    def forward(self, x):
        return F.conv2d(x, self.weight(), padding=1)


class Second(nn.Module):
    def __init__(self, layer, M):
        super().__init__()
        self.w = layer.weight
        self.register_buffer("M", M[None])

    def weight(self):
        return self.w * self.M

    def forward(self, x):
        return F.conv2d(x, self.weight(), padding=1)


class Inside(nn.Module):
    def __init__(self, b, R):
        super().__init__()
        self.b = b
        self.register_buffer("R", R[None])
        self.register_buffer("size", self.R.sum((0, 2, 3)))

    def forward(self, x):
        if not self.training:
            return self.b(x)
        b = self.b
        n = self.size * len(x)
        r = self.R
        m = (r * x).sum((0, 2, 3)) / n
        d = x - m[None, :, None, None]
        v = (r * d.square()).sum((0, 2, 3)) / n
        with torch.no_grad():
            b.num_batches_tracked.add_(1)
            b.running_mean.lerp_(m, b.momentum)
            b.running_var.lerp_(v * n / (n - 1.0), b.momentum)
        return (
            d * (b.weight * torch.rsqrt(v + b.eps))[None, :, None, None]
            + b.bias[None, :, None, None]
        )


def hcol(f):
    return 0


def kcol(f):
    return 1
