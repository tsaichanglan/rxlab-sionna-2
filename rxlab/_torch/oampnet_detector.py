# OAMP-Net2 MIMO detector for the MDX project.
#
# Model-driven deep-learning MIMO detector obtained by unfolding the
# Orthogonal-AMP (OAMP) iteration and adding four trainable scalars per layer:
#
#   H. He, C.-K. Wen, S. Jin, G. Y. Li, "Model-Driven Deep Learning for MIMO
#   Detection", IEEE Trans. Signal Process., 2020 (arXiv:1907.09439);
#   see references/OAMPNet2.pdf, eqs. (24)-(29).
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/oampnet_detector.py; see that file
# for the derivation and the per_stream extension.

"""OAMP-Net2: complex-valued, QAM-general, soft-output; drops into Sionna's
OFDM/PUSCH receiver in place of LinearDetector/KBestDetector.

Per layer t:

    v_t^2 = (||y - H x_t||^2 - tr(R)) / tr(H^H H)
    W_t   = (Nt / tr(W~_t H)) W~_t,  W~_t = v_t^2 H^H (v_t^2 H H^H + R)^-1
    r_t   = x_t + gamma_t W_t (y - H x_t)
    tau_t^2 = tr(C_t C_t^H) v_t^2 / Nt + theta_t^2 tr(W_t R W_t^H) / Nt,  C_t = I - theta_t W_t H
    x_t+1 = phi_t (E{x | r_t, tau_t^2} - xi_t r_t)

Trainable: gamma, theta, phi, xi (one per layer, or per layer and stream with
``per_stream=True``); gamma=theta=phi=1, xi=0 is classical OAMP. The weights
are created at the first call (their per-stream shape needs N_t), in the TF
order gamma, theta, phi, xi.
"""

import torch
from sionna.phy.mapping import Constellation, SymbolLogits2LLRs
from sionna.phy.ofdm import OFDMDetector
from torch import nn
from torch.nn.parameter import UninitializedParameter

__all__ = ["OAMPNet2Detector", "OFDMOAMPNet2Detector"]


class OAMPNet2Detector(nn.Module):
    """Called with ``(y, h, s)``: y [..., Nr], h [..., Nr, Nt], s [..., Nr, Nr].
    Returns LLRs [..., Nt, num_bits_per_symbol] (``output="bit"``) or logits
    [..., Nt, num_points]."""

    def __init__(self, num_iter=4, output="bit", demapping_method="maxlog",
                 constellation_type=None, num_bits_per_symbol=None, constellation=None,
                 hard_out=False, diag_load=1e-6, per_stream=False, **kwargs):
        super().__init__()
        assert output in ("bit", "symbol"), "Unknown output value."
        assert num_iter >= 1, "num_iter must be >= 1."
        self._num_iter = int(num_iter)
        self._output = output
        self._hard_out = hard_out
        self._diag_load = float(diag_load)
        self._per_stream = bool(per_stream)
        self._constellation = Constellation.check_or_create(
            constellation_type=constellation_type, num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation)
        nbps = self._constellation.num_bits_per_symbol
        if output == "bit":
            self._logits2llrs = SymbolLogits2LLRs(demapping_method, nbps, hard_out=hard_out)
        self._eps = 5e-13
        self._gamma = UninitializedParameter()
        self._theta = UninitializedParameter()
        self._phi = UninitializedParameter()
        self._xi = UninitializedParameter()

    def _build(self, num_streams, device):
        shape = (self._num_iter, num_streams) if self._per_stream else (self._num_iter,)
        with torch.no_grad():
            for name, v in (("_gamma", 1.), ("_theta", 1.), ("_phi", 1.), ("_xi", 0.)):
                p = getattr(self, name)
                p.materialize(shape, device=device, dtype=torch.float32)
                p.fill_(v)

    @property
    def num_iter(self):
        return self._num_iter

    @property
    def per_stream(self):
        return self._per_stream

    @property
    def constellation(self):
        return self._constellation

    def _symbol_logits(self, r, tau2, points):
        d2 = (r.unsqueeze(-1) - points).abs().square()
        return -d2 / tau2.clamp_min(self._eps).unsqueeze(-1)

    def forward(self, y, h, s):
        cdt = torch.complex64
        y, h, s = y.to(cdt), h.to(cdt), s.to(cdt)
        num_streams, num_rx_ant = h.shape[-1], h.shape[-2]
        if isinstance(self._gamma, UninitializedParameter):
            self._build(num_streams, h.device)
        points = self._constellation.points.to(device=h.device, dtype=cdt)
        nt = float(num_streams)
        y_vec = y.unsqueeze(-1)
        hhh = h @ h.mH
        tr_hh = h.abs().square().sum(dim=(-2, -1)).clamp_min(self._eps)
        tr_s = s.diagonal(dim1=-2, dim2=-1).real.sum(-1)
        eye_nr = torch.eye(num_rx_ant, dtype=cdt, device=h.device)
        eye_nt = torch.eye(num_streams, dtype=cdt, device=h.device)
        x_hat = torch.zeros(*y_vec.shape[:-2], num_streams, 1, dtype=cdt, device=h.device)
        logits = None
        for t in range(self._num_iter):
            gamma, theta, phi, xi = self._gamma[t], self._theta[t], self._phi[t], self._xi[t]
            gamma_col = gamma[:, None] if self._per_stream else gamma
            theta_col = theta[:, None] if self._per_stream else theta

            resid = y_vec - h @ x_hat
            v2 = ((resid.abs().square().sum(dim=(-2, -1)) - tr_s) / tr_hh).clamp_min(self._eps)
            v2_c = v2.to(cdt)[..., None, None]
            a = v2_c * hhh + s
            if self._diag_load > 0.0:
                load = self._diag_load * a.diagonal(dim1=-2, dim2=-1).real.mean(-1)
                a = a + load.to(cdt)[..., None, None] * eye_nr
            w_hat = v2_c * torch.linalg.solve(a, h).mH
            tr_wh = (w_hat * h.transpose(-2, -1)).sum(dim=(-2, -1))
            w = (nt / tr_wh)[..., None, None] * w_hat

            r = x_hat + gamma_col.to(cdt) * (w @ resid)
            c = eye_nt - theta_col.to(cdt) * (w @ h)
            wsw = ((w @ s) * w.conj()).real
            if self._per_stream:
                row_cc = c.abs().square().sum(-1)
                tau2 = row_cc * v2[..., None] + theta.square() * wsw.sum(-1)
            else:
                tr_cc = c.abs().square().sum(dim=(-2, -1))
                tau2 = (tr_cc * v2 + theta.square() * wsw.sum(dim=(-2, -1))) / nt
                tau2 = tau2[..., None].expand(*tau2.shape, num_streams)
            tau2 = tau2.clamp_min(self._eps)

            r_vec = r.squeeze(-1)
            logits = self._symbol_logits(r_vec, tau2, points)
            probs = torch.softmax(logits, dim=-1)
            x_post = (probs.to(cdt) * points).sum(-1)
            x_hat = (phi.to(cdt) * (x_post - xi.to(cdt) * r_vec)).unsqueeze(-1)

        if self._output == "bit":
            return self._logits2llrs(logits)
        if self._hard_out:
            return logits.argmax(-1).to(torch.int32)
        return logits

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


class OFDMOAMPNet2Detector(OFDMDetector):
    """OAMP-Net2 for the OFDM waveform (drop-in for LinearDetector /
    KBestDetector in PUSCHReceiver). ``.detector`` holds the parameters."""

    def __init__(self, output, resource_grid, stream_management, num_iter=4,
                 demapping_method="maxlog", constellation_type=None, num_bits_per_symbol=None,
                 constellation=None, hard_out=False, diag_load=1e-6, per_stream=False,
                 **kwargs):
        detector = OAMPNet2Detector(num_iter=num_iter, output=output,
                                    demapping_method=demapping_method,
                                    constellation_type=constellation_type,
                                    num_bits_per_symbol=num_bits_per_symbol,
                                    constellation=constellation, hard_out=hard_out,
                                    diag_load=diag_load, per_stream=per_stream)
        super().__init__(detector=detector, output=output, resource_grid=resource_grid,
                         stream_management=stream_management, **kwargs)

    @property
    def detector(self):
        return self._detector
