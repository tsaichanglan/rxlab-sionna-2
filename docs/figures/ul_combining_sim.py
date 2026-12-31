"""Numbers and checks for docs/uplink-combining-srs.html.

    python docs/figures/ul_combining_sim.py [--slots 400]

Sum rate left after combining the TRX to one stream per layer, relative to all TRX, when
the SRS covers other PRBs than the PUSCH. The DU knows the combined channel exactly, so
only the loss of the combining is measured. One UE = one layer, precoder (1, 1)/sqrt(2).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rxlab._torch.bs_array import BSArray  # noqa: E402

C64, PRB = torch.complex64, 12 * 30e3
SITES = [f"munich_{i:02d}_n78" for i in range(4)]
FC = 3.5e9


def load(array, dev):
    out = []
    for s in SITES:
        with np.load(ROOT / f"assets/data/rt/{s}_paths.npz") as f:
            a, tau, k, d = (torch.from_numpy(f[n]).to(dev) for n in ("a", "tau", "k", "d"))
        a = array.apply(a, d)                                     # [N, A, 2, P]
        a = a / a.abs().square().sum(-1).mean((1, 2)).sqrt()[:, None, None, None]
        out.append((a.sum(2) / math.sqrt(2), tau, k))             # layer channel, P H
    return out


def channel(a, tau, fd, prb, t):
    """[L, A, P] paths -> [F, A, L] at the centres of the PRBs ``prb``, time ``t``."""
    ph = torch.exp(-2j * math.pi * (tau[:, None] * prb[:, None] * PRB - fd[:, None] * t))
    return torch.einsum("lap,lfp->fal", a, ph.to(a))


def loewdin(v):
    """Orthonormal basis closest to the columns of v: v (v^H v)^(-1/2)."""
    u, _, w = torch.linalg.svd(v, full_matrices=False)
    return u @ w


def rate(h, w, no):
    """Mean over PRBs of the sum rate with an LMMSE detector; w has orthonormal columns."""
    g = w.mH @ h if w is not None else h
    n = g.shape[-1]
    e = torch.linalg.inv(torch.eye(n).to(g) + g.mH @ g / no)
    return -torch.log2(e.diagonal(dim1=-2, dim2=-1).real).sum(-1).mean().item()


def top_vectors(b):
    """[L, A, A] -> dominant eigenvector of every user -> orthonormal W."""
    return loewdin(torch.linalg.eigh(b)[1][..., -1].T)


def dft(rows, cols):
    f = lambda m: torch.fft.fft(torch.eye(m, dtype=torch.complex128), norm="ortho")
    return torch.block_diag(*[torch.kron(f(rows), f(cols))] * 2).to(C64)


def dft_topk(z, d, s, nv):
    """The rule of rxlab/_torch/fronthaul.py: s/2 directions, both polarisations."""
    e = (d.mH @ z).abs().square().sum(0)                          # [A, L]
    e = (e / e.sum(0)).sum(-1).unflatten(0, (2, -1)).sum(0)
    i = e.topk(s // 2).indices
    return d[:, torch.cat([i, i + d.shape[1] // 2])]


def dft_greedy(z, d, s, no):
    """Add the beam port with the largest mean log det(I + H^H W W^H H / no)."""
    g = d.mH @ z                                                  # [F, A, L]
    n = z.shape[-1]
    q = torch.eye(n).to(z).expand(len(z), n, n).clone()           # inverse Gram matrices
    left = torch.ones(d.shape[1], dtype=torch.bool, device=z.device)
    sel = []
    for _ in range(s):
        gain = torch.einsum("fal,flm,fam->fa", g, q, g.conj()).real / no
        i = torch.log2(1 + gain).mean(0).masked_fill(~left, -1).argmax().item()
        left[i] = False
        sel.append(i)
        v = g[:, i].conj()[..., None]                             # [F, L, 1]
        qv = q @ v
        q = q - qv @ qv.mH / (no + (v.mH @ qv).real)
    return d[:, sel]


def predict(z, srs, pusch, nv, rho_t):
    """Per user: B = mean over the PUSCH PRBs of E[h h^H | SRS] (MMSE prediction).

    Frequency correlation from the SRS itself: exponential delay profile, fitted to the
    correlation between neighbouring PRBs. Spatial covariance: average over the SRS PRBs.
    """
    f, a, n = z.shape
    out = []
    for l in range(n):
        x = z[:, :, l]                                            # [F, A]
        r = x.T @ x.conj() / f - nv * torch.eye(a).to(x)          # spatial covariance
        p = r.diagonal().real.sum().clamp_min(1e-3) / a
        r1 = (x[1:] * x[:-1].conj()).sum() / ((f - 1) * a * p)    # lag 1
        m = r1.abs().clamp(max=.99999).item()
        s = math.sqrt(1 / m ** 2 - 1)                             # 2 pi df tau_rms
        phi = math.atan2(r1.imag.item(), r1.real.item()) + math.atan(s)
        rho = lambda dn: torch.exp(1j * phi * dn) / (1 + 1j * s * dn)
        c = rho(srs[:, None] - srs[None]).to(x) + nv / p * torch.eye(f).to(x)
        k = rho_t * rho(pusch[:, None] - srs[None]).to(x)         # [Fp, F]
        w = torch.linalg.solve(c, k.mH).mH
        hh = w @ x                                                # predicted channel
        known = (w * k.conj()).sum(-1).real.clamp(0, 1).mean()    # share of the power
        lam, v = torch.linalg.eigh(r)
        rp = (v * lam.clamp_min(0)) @ v.mH
        out.append(hh.T @ hh.conj() / len(hh) + (1 - known) * rp)
    return torch.stack(out)


def run(panel, gap, speed, delay, snr_db, slots, width=48, g_srs=8., inside=False, seed=1):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, layers = panel
    arr = BSArray(rows, 8, "cross", .7, .5, "tr38901", 3, 8.)
    data, d = load(arr, dev), dft(arr.trx_rows, 8).to(dev)
    no, nv = 10 ** (-snr_db / 10), 10 ** (-(snr_db + g_srs) / 10)
    gen = torch.Generator().manual_seed(seed)
    srs = torch.arange(width, device=dev).float()
    pusch = (width // 2 - 2 if inside else width + gap) + torch.arange(4, device=dev).float()
    tot = {}
    for i in range(slots):
        a, tau, k = data[i % len(data)]
        ue = torch.randperm(len(a), generator=gen)[:layers].to(dev)
        phi = 2 * math.pi * torch.rand(layers, 1, generator=gen).to(dev)
        fd = speed / 3.6 * (k[ue][..., 0] * phi.cos() + k[ue][..., 1] * phi.sin()) * FC / 3e8
        h = channel(a[ue], tau[ue], fd, pusch, 0.)
        z = channel(a[ue], tau[ue], fd, srs, -delay)
        noise = torch.view_as_complex(torch.randn(*z.shape, 2, generator=gen)).to(dev)
        z = z + math.sqrt(nv / 2) * noise
        rho_t = float(torch.special.bessel_j0(torch.tensor(
            2 * math.pi * speed / 3.6 * FC / 3e8 * delay)))
        near = z[(srs[:, None] - pusch[None]).abs().argmin(0)] if inside else z[-4:]
        cov = lambda x: torch.einsum("fal,fbl->lab", x, x.conj()) / len(x)
        ws = {"all": None,
              "ideal": top_vectors(cov(h)),
              "nearest": top_vectors(cov(near)),
              "covariance": top_vectors(cov(z)),
              "predict": top_vectors(predict(z, srs, pusch, nv, rho_t)),
              "dft_topk": dft_topk(z, d, layers, nv),
              "dft_greedy": dft_greedy(z[::4], d, layers, no),
              "dft_greedy_2x": dft_greedy(z[::4], d, 2 * layers, no)}
        for n, w in ws.items():
            if w is not None and i == 0:                          # noise must stay white
                assert (w.mH @ w - torch.eye(w.shape[1]).to(w)).abs().max() < 1e-4, n
            tot.setdefault(n, []).append(rate(h, w, no))
        if i == 0:                                                # lossless on one PRB
            r0, r1 = rate(h[:1], None, no), rate(h[:1], loewdin(h[0]), no)
            assert abs(r0 - r1) < 1e-2 * r0, (r0, r1)
    m = {n: float(np.mean(v)) for n, v in tot.items()}
    return {n: v / m["all"] * 100 if n != "all" else v for n, v in m.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("--out", default=None)
    o = ap.parse_args()
    res = {}
    for name, panel in (("32TR", (6, 4)), ("64TR", (12, 8))):
        for snr in (-5., 5.):
            for gap in ("inside", 0, 8, 32, 96, 200):
                ins = gap == "inside"
                r = run(panel, 0 if ins else gap, 3., 5e-3, snr, o.slots, inside=ins)
                res[f"{name} snr{snr:g} gap {gap}"] = r
                print(name, snr, gap, {k: round(v, 1) for k, v in r.items()}, flush=True)
        for speed, delay in ((3., 5e-3), (3., 2e-2), (30., 5e-3), (30., 2e-2)):
            r = run(panel, 0, speed, delay, -5., o.slots, inside=True)
            res[f"{name} v{speed:g} d{delay * 1e3:g}"] = r
            print(name, "age", speed, delay, {k: round(v, 1) for k, v in r.items()}, flush=True)
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1))
