from pathlib import Path
import os, sys, json, hashlib, math, copy, random, time
import torch, numpy as np
from torch import nn
import torch.nn.functional as F


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


import layers as ce, unet as mt

ARCH = ["U"]
TASK = ["adaptbnS"]


def description(k):
    if k in ["scratch", "SV", "SO"]:
        return ("scratch", "S")
    if k in ["HS", "HP"]:
        return ("donor", k[-1])
    assert k in TASK
    return (k[:-1], k[-1])


def network(a):
    assert a in ARCH
    return mt.Net() if a == "U" else None


def blocks(net):
    return [*net.enc, *getattr(net, "dec", [])]


class Adapter(mt.Adapter):
    def forward(self, x):
        return F.conv2d(
            x, self.joint(), padding=self.m.padding, dilation=self.m.dilation
        )


def patch(m, k):
    (method, _) = description(k)
    if method in ["adaptbn", "adapter"]:
        m.requires_grad_(False)
        for p in blocks(m):
            for j in (0, 3):
                p[j] = Adapter(p[j], 4)
        m.head.requires_grad_(True)
    if k in ["SO", "SV"]:
        p = m.enc[0]
        (K, A, R) = ce.scaffold("lunar")
        p[0] = ce.First("lunar", p[0], K)
        p[1] = ce.Inside(p[1], R)
        if k == "SV":
            p[3] = ce.Second(p[3], A)
    return m


@torch.no_grad()
def collapse(m, k):
    if k in ("SV", "SO"):
        p = m.enc[0]
        p[1] = p[1].b
        for j in [0, 3] if k == "SV" else [0]:
            w = p[j].weight()
            q = nn.Conv2d(w.size(1), w.size(0), 3, padding=1, bias=False).to(w.device)
            q.weight.copy_(w)
            p[j] = q
    for p in blocks(m):
        for j in (0, 3):
            r = p[j]
            if isinstance(r, Adapter):
                w = r.joint().clone()
                p[j] = r.m
                p[j].weight.copy_(w)
    if k not in ("HS", "HP"):
        m.enc[0][0].weight[:, 1] = 0.0
    return m.eval()


def digest_state(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def count(net, k):
    pars = sum((u.numel() for u in net.parameters() if u.requires_grad))
    active = pars
    if k in ["SV", "SO"]:
        active -= 32 * 18 - 32
        if k == "SV":
            active -= (32 * 9 - int(ce.scaffold("lunar")[1].sum())) * 32
    elif k not in ("HS", "HP"):
        active -= 4 * 9 if description(k)[0] in ("adapter", "adaptbn") else 32 * 9
    return (pars, active)
