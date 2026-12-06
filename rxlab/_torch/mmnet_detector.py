# MMNet MIMO detector for the MDX project.
#
# Deep-learning MIMO detector built on iterative soft-thresholding:
#
#   M. Khani, M. Alizadeh, J. Hoydis, P. Fleming, "Adaptive Neural Signal
#   Detection for Massive MIMO", arXiv:1906.04610, 2019;
#   see references/nvidia-MMNet.pdf, eqs. (11)-(14).
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/mmnet_detector.py; see that file for
# the derivation and the caveats on linear_type="full".

"""MMNet: per layer ``z_t = x_t + A_t (y - H x_t)`` then the Gaussian (MMSE)
denoiser with per-stream rescaled noise variance.

* ``linear_type="iid"``: ``A_t = theta1_t^2 H^H`` (weights theta1 [T], theta2 [T, Nt]).
* ``linear_type="full"``: free ``A_t`` (a_real, a_imag [T, Nt, Nr]; theta2).
* ``linear_type="online"``: :class:`MMNetOnlineDetector`, fits ``A_t`` per call
  on synthetic data drawn from the estimated channel (Algorithm 1); no weights.

Weights are created at the first call (shapes need Nr, Nt), in the TF order.
"""

import torch
from sionna.phy.mapping import Constellation, SymbolLogits2LLRs
from sionna.phy.ofdm import OFDMDetector
from sionna.phy.utils import normal, randint
from torch import nn
from torch.nn.parameter import UninitializedParameter

__all__ = ["MMNetDetector", "MMNetOnlineDetector", "OFDMMMNetDetector"]

_CDT = torch.complex64


class MMNetDetector(nn.Module):
    """Called with ``(y, h, s)``; returns LLRs [..., Nt, nbps] or logits."""

    def __init__(self, num_iter=10, linear_type="iid", output="bit", demapping_method="maxlog",
                 constellation_type=None, num_bits_per_symbol=None, constellation=None,
                 hard_out=False, **kwargs):
        super().__init__()
        assert output in ("bit", "symbol"), "Unknown output value."
        assert linear_type in ("iid", "full"), "Unknown linear_type value."
        assert num_iter >= 1, "num_iter must be >= 1."
        self._num_iter = int(num_iter)
        self._linear_type = linear_type
        self._output = output
        self._hard_out = hard_out
        self._constellation = Constellation.check_or_create(
            constellation_type=constellation_type, num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation)
        if output == "bit":
            self._logits2llrs = SymbolLogits2LLRs(
                demapping_method, self._constellation.num_bits_per_symbol, hard_out=hard_out)
        self._eps = 1e-9
        self._init_weights()

    def _init_weights(self):
        if self._linear_type == "iid":
            self._theta1 = UninitializedParameter()
        else:
            self._a_real = UninitializedParameter()
            self._a_imag = UninitializedParameter()
        self._theta2 = UninitializedParameter()

    def _build(self, num_rx_ant, num_streams, device):
        T = self._num_iter
        with torch.no_grad():
            if self._linear_type == "iid":
                self._theta1.materialize((T,), device=device, dtype=torch.float32)
                self._theta1.fill_(1.)
            else:
                g = torch.Generator(device="cpu")
                for name, seed in (("_a_real", 1), ("_a_imag", 2)):
                    p = getattr(self, name)
                    p.materialize((T, num_streams, num_rx_ant), device=device,
                                  dtype=torch.float32)
                    g.manual_seed(seed)
                    p.copy_(torch.randn(p.shape, generator=g) * 0.01)
            self._theta2.materialize((T, num_streams), device=device, dtype=torch.float32)
            self._theta2.fill_(1.)

    @property
    def num_iter(self):
        return self._num_iter

    @property
    def linear_type(self):
        return self._linear_type

    @property
    def constellation(self):
        return self._constellation

    def _points(self, device):
        return self._constellation.points.to(device=device, dtype=_CDT)

    def _symbol_logits(self, z, s2, points):
        d2 = (z.unsqueeze(-1) - points).abs().square()
        return -d2 / s2.clamp_min(self._eps).unsqueeze(-1)

    def _run_layers(self, y, h, s, a_fn, t2_fn):
        """The T layers; ``a_fn(t)`` -> A_t, ``t2_fn(t)`` -> theta2_t."""
        num_streams = h.shape[-1]
        nt = float(num_streams)
        points = self._points(h.device)
        y_vec = y.unsqueeze(-1)
        tr_hh = h.abs().square().sum(dim=(-2, -1)).clamp_min(self._eps)
        tr_s = s.diagonal(dim1=-2, dim2=-1).real.sum(-1)
        eye_nt = torch.eye(num_streams, dtype=_CDT, device=h.device)
        x_hat = torch.zeros(*y_vec.shape[:-2], num_streams, 1, dtype=_CDT, device=h.device)
        logits = None
        for t in range(self._num_iter):
            resid = y_vec - h @ x_hat
            a = a_fn(t)
            z = x_hat + a @ resid
            v2 = ((resid.abs().square().sum(dim=(-2, -1)) - tr_s) / tr_hh).clamp_min(self._eps)
            c = eye_nt - a @ h
            tr_cc = c.abs().square().sum(dim=(-2, -1))
            tr_ara = ((a @ s) * a.conj()).real.sum(dim=(-2, -1))
            s2 = ((tr_cc * v2 + tr_ara) / nt)[..., None] * t2_fn(t)
            z_vec = z.squeeze(-1)
            logits = self._symbol_logits(z_vec, s2, points)
            x_hat = (torch.softmax(logits, dim=-1).to(_CDT) * points).sum(-1).unsqueeze(-1)
        return logits

    def _finalize(self, logits):
        if self._output == "bit":
            return self._logits2llrs(logits)
        if self._hard_out:
            return logits.argmax(-1).to(torch.int32)
        return logits

    def forward(self, y, h, s):
        y, h, s = y.to(_CDT), h.to(_CDT), s.to(_CDT)
        if isinstance(self._theta2, UninitializedParameter):
            self._build(h.shape[-2], h.shape[-1], h.device)
        if self._linear_type == "iid":
            h_adj = h.mH

            def a_fn(t):
                return self._theta1[t].square().to(_CDT) * h_adj
        else:
            def a_fn(t):
                return torch.complex(self._a_real[t], self._a_imag[t])

        return self._finalize(self._run_layers(y, h, s, a_fn, lambda t: self._theta2[t]))

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


class MMNetOnlineDetector(MMNetDetector):
    """MMNet with online, per-channel-realisation fitting of A_t (Algorithm 1,
    all resource elements in parallel, A_t initialised at the scaled matched
    filter). No persistent weights. Gradients are computed even under
    ``torch.inference_mode`` (the fit is part of detection)."""

    def __init__(self, num_iter=10, num_online_iter=4, online_lr=1e-3, num_online_samples=4,
                 **kwargs):
        kwargs.pop("linear_type", None)
        super().__init__(num_iter=num_iter, linear_type="full", **kwargs)
        self._num_online_iter = int(num_online_iter)
        self._online_lr = float(online_lr)
        self._num_online_samples = int(num_online_samples)

    def _init_weights(self):
        pass   # nothing persistent

    @property
    def num_online_iter(self):
        return self._num_online_iter

    def _draw_synthetic(self, h, sigma2, num_samples):
        points = self._points(h.device)
        idx = randint(0, points.shape[0], (num_samples, *h.shape[:-2], h.shape[-1]),
                      device=h.device)
        x = points[idx]
        hx = (h.unsqueeze(0) @ x.unsqueeze(-1)).squeeze(-1)
        std = (sigma2.clamp_min(self._eps) / 2.0).sqrt().unsqueeze(-1)
        n = torch.complex(normal(hx.shape, device=h.device) * std,
                          normal(hx.shape, device=h.device) * std)
        return x, hx + n

    def forward(self, y, h, s):
        with torch.inference_mode(False), torch.enable_grad():
            y, h, s = y.to(_CDT).clone(), h.to(_CDT).clone(), s.to(_CDT).clone()
            return self._fit_and_detect(y, h, s).detach()

    def _fit_and_detect(self, y, h, s):
        num_streams = h.shape[-1]
        T, S = self._num_iter, self._num_online_samples
        points = self._points(h.device)
        sigma2 = s.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        scale = h.abs().square().sum(dim=(-2, -1)) / num_streams
        a0 = h.mH / scale.clamp_min(self._eps).to(_CDT)[..., None, None]
        a = torch.stack([a0] * T, dim=-3).detach()
        t2 = torch.ones(*h.shape[:-2], T, num_streams, device=h.device)
        h_s, s_s = h.unsqueeze(0), s.unsqueeze(0)

        def logits_for(y_in, h_in, s_in, a_in, t2_in):
            return self._run_layers(y_in, h_in, s_in, lambda t: a_in[..., t, :, :],
                                    lambda t: t2_in[..., t, :])

        m_a = torch.zeros_like(a)
        v_a = torch.zeros_like(a.real)
        m_t = torch.zeros_like(t2)
        v_t = torch.zeros_like(t2)
        b1, b2, eps_adam, lr = 0.9, 0.999, 1e-8, self._online_lr
        for step in range(1, self._num_online_iter + 1):
            x_syn, y_syn = self._draw_synthetic(h, sigma2, S)
            a.requires_grad_(True)
            t2.requires_grad_(True)
            lg = logits_for(y_syn, h_s, s_s, a.unsqueeze(0), t2.unsqueeze(0))
            x_est = (torch.softmax(lg, dim=-1).to(_CDT) * points).sum(-1)
            loss = (x_est - x_syn).abs().square().mean()
            g_a, g_t = torch.autograd.grad(loss, [a, t2])
            # complex gradient: torch and TF both return the steepest-ascent
            # direction for a real loss (conjugate Wirtinger convention)
            with torch.no_grad():
                m_a = b1 * m_a + (1 - b1) * g_a
                v_a = b2 * v_a + (1 - b2) * g_a.abs().square()
                a = a - lr * (m_a / (1 - b1 ** step)) / \
                    ((v_a / (1 - b2 ** step)).sqrt() + eps_adam).to(_CDT)
                m_t = b1 * m_t + (1 - b1) * g_t
                v_t = b2 * v_t + (1 - b2) * g_t.square()
                t2 = t2 - lr * (m_t / (1 - b1 ** step)) / \
                    ((v_t / (1 - b2 ** step)).sqrt() + eps_adam)
        with torch.no_grad():
            return self._finalize(logits_for(y, h, s, a, t2))


class OFDMMMNetDetector(OFDMDetector):
    """MMNet for the OFDM waveform; ``linear_type`` "iid" | "full" | "online".
    ``.detector`` holds the parameters."""

    def __init__(self, output, resource_grid, stream_management, num_iter=10,
                 linear_type="iid", demapping_method="maxlog", constellation_type=None,
                 num_bits_per_symbol=None, constellation=None, hard_out=False,
                 num_online_iter=4, online_lr=1e-3, num_online_samples=4, **kwargs):
        common = dict(num_iter=num_iter, output=output, demapping_method=demapping_method,
                      constellation_type=constellation_type,
                      num_bits_per_symbol=num_bits_per_symbol, constellation=constellation,
                      hard_out=hard_out)
        if linear_type == "online":
            detector = MMNetOnlineDetector(num_online_iter=num_online_iter, online_lr=online_lr,
                                           num_online_samples=num_online_samples, **common)
        else:
            detector = MMNetDetector(linear_type=linear_type, **common)
        super().__init__(detector=detector, output=output, resource_grid=resource_grid,
                         stream_management=stream_management, **kwargs)

    @property
    def detector(self):
        return self._detector
