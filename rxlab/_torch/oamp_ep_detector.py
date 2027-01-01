"""OAMP detector with a variance per stream, started from LMMSE (``oampep``).

OAMP-Net2 (:mod:`rxlab._torch.oampnet_detector`) gets its error variance from the residual
``||y - H x||^2 - tr(R)`` of one resource element: a noisy number, shared by all streams, and
close to zero after a wrong but consistent decision. Here the variance comes from the symbol
decisions themselves, as in expectation propagation (EP; Cespedes et al., "Expectation
Propagation Detection for High-Order High-Dimensional MIMO Systems", 2014).

State: a Gaussian prior per stream, mean m and variance v, at first 0 and 1. Every layer:

    LMMSE with that prior: Sigma = (G + diag(1/v))^-1,  G = H^H R^-1 H
        mu = m + Sigma H^H R^-1 (y - H m)
    remove the stream's own prior: r = m + (mu - m) / (1 - Sigma_kk / v),
        1 / tau = 1 / Sigma_kk - 1 / v
    decide: mean x and variance p of the symbol given r, with tau times a learned factor
    new prior: 1/v = 1/p - xi / tau,  m / v = x / p - xi r / tau;  damped with beta

The first layer is the LMMSE detector, exactly. Trainable per layer: beta, xi and the factor on
tau, exp(a0 + a1 ln tau + a2 ln tau_1), and the same form for the final LLRs. tau_1 is the
stream's error variance after the first layer (LMMSE): large for users that are hard to separate,
whose later decisions EP trusts too much. All of them are shared by the streams,
so the detector does not depend on the order of the users. With ``num_iter=1`` only the LLR
factor is left: LMMSE with learned LLR scaling.
"""

import torch
from sionna.phy.mapping import Constellation, SymbolLogits2LLRs
from sionna.phy.ofdm import OFDMDetector
from torch import nn

__all__ = ["OAMPEPDetector", "OFDMOAMPEPDetector"]


class OAMPEPDetector(nn.Module):
    """Called with ``(y, h, s)``: y [..., Nr], h [..., Nr, Nt], s [..., Nr, Nr].
    Returns LLRs [..., Nt, num_bits_per_symbol]."""

    def __init__(self, num_iter=6, demapping_method="maxlog", num_bits_per_symbol=None,
                 constellation_type="qam", min_var=1e-4):
        super().__init__()
        self.num_iter, self._min_var = int(num_iter), float(min_var)
        self.constellation = Constellation.check_or_create(
            constellation_type=constellation_type, num_bits_per_symbol=num_bits_per_symbol)
        self._logits2llrs = SymbolLogits2LLRs(demapping_method, num_bits_per_symbol)
        n = self.num_iter - 1
        self.beta = nn.Parameter(torch.full((n,), 0.5))       # sigmoid: damping, 1 = none
        self.xi = nn.Parameter(torch.full((n,), 3.0))         # sigmoid: 1 = EP
        self.scale = nn.Parameter(torch.tensor([1., 0., 0.]).repeat(n, 1))      # a0, a1, a2
        self.out_scale = nn.Parameter(torch.zeros(3))

    @staticmethod
    def _scaled(tau, tau1, a):
        return tau * torch.exp((a[0] + a[1] * tau.log() + a[2] * tau1.log()).clamp(-6, 6))

    def forward(self, y, h, s):
        cdt = torch.complex64
        y, h, s = y.to(cdt), h.to(cdt), s.to(cdt)
        points = self.constellation.points.to(device=h.device, dtype=cdt)
        sol = torch.linalg.solve(s, torch.cat([h, y.unsqueeze(-1)], -1))
        g, z = (h.mH @ sol).split([h.shape[-1], 1], -1)
        z = z.squeeze(-1)
        eye = torch.eye(h.shape[-1], dtype=cdt, device=h.device)
        lam = torch.ones_like(z.real)                         # 1 / v
        gam = torch.zeros_like(z)                             # m / v
        for t in range(self.num_iter):
            v = 1 / lam
            m, q = v * gam, v.sqrt()
            # Sigma = Q B Q, B = (I + A)^-1, A = Q G Q: well conditioned for any v
            a = q[..., :, None] * g * q[..., None, :]
            b = torch.linalg.inv(eye + a)
            d = z - (g @ m.unsqueeze(-1)).squeeze(-1)
            step = q * (b @ (q * d).unsqueeze(-1)).squeeze(-1)
            # 1 - B_kk = (B A)_kk, without the cancellation
            gain = (b * a.transpose(-2, -1)).sum(-1).real.clamp_min(1e-9)
            r = m + step / gain
            tau = v * b.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-9) / gain
            if t == 0:
                tau1 = tau
            d2 = (r.unsqueeze(-1) - points).abs().square()
            if t == self.num_iter - 1:
                return self._logits2llrs(-d2 / self._scaled(tau, tau1, self.out_scale)[..., None])
            tau = self._scaled(tau, tau1, self.scale[t])
            w = torch.softmax(-d2 / tau[..., None], -1)
            x = (w.to(cdt) * points).sum(-1)
            p = (w * (x.unsqueeze(-1) - points).abs().square()).sum(-1).clamp_min(self._min_var)
            xi, beta = torch.sigmoid(self.xi[t]), torch.sigmoid(self.beta[t])
            lam_new = 1 / p - xi / tau
            gam_new = x / p - xi * r / tau
            # EP can ask for a negative variance; that stream then keeps its prior
            ok = lam_new > 0.5
            cap = (1 / (self._min_var * lam_new.clamp_min(0.5))).clamp_max(1.)
            lam = torch.where(ok, (1 - beta) * lam + beta * cap * lam_new, lam)
            gam = torch.where(ok, (1 - beta) * gam + beta * cap * gam_new, gam)


class OFDMOAMPEPDetector(OFDMDetector):
    """Drop-in for LinearDetector in PUSCHReceiver; ``.detector`` holds the parameters."""

    def __init__(self, resource_grid, stream_management, num_bits_per_symbol, num_iter=6,
                 demapping_method="maxlog", **kwargs):
        super().__init__(detector=OAMPEPDetector(num_iter, demapping_method,
                                                 num_bits_per_symbol),
                         output="bit", resource_grid=resource_grid,
                         stream_management=stream_management, **kwargs)

    @property
    def detector(self):
        return self._detector
