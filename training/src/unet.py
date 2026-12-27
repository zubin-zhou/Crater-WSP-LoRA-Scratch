from pathlib import Path
import os, sys, json, hashlib, math, copy, random, time
import torch, numpy as np
from torch import nn
import torch.nn.functional as F


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class ConvPair(nn.Sequential):
    def __init__(self, n, m):
        super().__init__(
            nn.Conv2d(n, m, 3, padding=1, bias=False),
            nn.BatchNorm2d(m),
            nn.ReLU(),
            nn.Conv2d(m, m, 3, padding=1, bias=False),
            nn.BatchNorm2d(m),
            nn.ReLU(),
        )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList(
            [ConvPair(i, j) for (i, j) in [(2, 32), (32, 64), (64, 128), (128, 256)]]
        )
        self.dec = nn.ModuleList([ConvPair(3 * i, i) for i in (128, 64, 32)])
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        feat = []
        for i, m in enumerate(self.enc):
            if i:
                x = F.max_pool2d(x, 2)
            x = m(x)
            feat.append(x)
        for i, m in enumerate(self.dec):
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = m(torch.cat([x, feat[2 - i]], 1))
        return self.head(x)[:, 0]


class Adapter(nn.Module):
    def __init__(self, m, rank=4):
        super().__init__()
        self.m = m
        (a, b) = m.weight.flatten(1).shape
        self.down = nn.Parameter(torch.empty(rank, b))
        self.up = nn.Parameter(torch.zeros(a, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def joint(self):
        return self.m.weight + (self.up @ self.down).reshape_as(self.m.weight)

    def forward(self, x):
        return F.conv2d(x, self.joint(), padding=1)


def batchmode(m, k):
    m.train()
    if k == "adapter":
        for b in m.modules():
            if isinstance(b, nn.BatchNorm2d):
                b.eval()


def order(sd, n, ep):
    r = np.random.default_rng([sd, 832])
    seq = []
    h = hashlib.sha256()
    for j in range(ep):
        u = r.permutation(n)
        b = r.integers(2, size=(n, 2), dtype="u1")
        h.update(u.tobytes())
        h.update(b.tobytes())
        for i in range(0, n, 8):
            seq.append((u[i : i + 8], b[i : i + 8]))
    return (seq, h.hexdigest())


def dice_loss(v, y):
    p = v.sigmoid()
    return (
        1.0
        - (
            (2 * (p * y).sum((1, 2)) + 1.0) / (p.sum((1, 2)) + y.sum((1, 2)) + 1.0)
        ).mean()
    )


def seedall(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
