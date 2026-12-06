# Stage-wise ablation of the MDX receiver (scripts/mdx-ablation-study.txt).
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/ablation_rx.py; see that module for
# the full discussion, in particular the four caveats on how the numbers may be
# read (out-of-distribution stages, the 'base' control, CHNN's data-aided LS
# needing _lmmse_init, and MDX-BDemapper == the classical demapper).
#
#   id    channel estimate   equaliser      demapper
#   ----  -----------------  -------------  -------------
#   base  LS+nn              LMMSE          Demapper       (split-baseline control)
#   1     MDX-CHNN           LMMSE          Demapper
#   2     LS+nn              MDX-LMMSE      Demapper
#   3     LS+nn              LMMSE          MDX-BDemapper
#   4     LS+nn              MDX-LMMSE      MDX-BDemapper
#   5     MDX-CHNN           MDX-LMMSE      Demapper
#   mdx   MDX-CHNN           MDX-LMMSE      MDX-BDemapper  (== the MDX receiver)
#
# The control partner is 'baseline_lsnn_lmmse' (MDX's own front end is LS+nn).
#
# Weights. MDX is not retrained: the full MDX checkpoint is loaded and unused
# stages are bypassed. The CGNN is retyped in place (no new parameters), so
# the MDX weight order is unchanged. Front ends:
#   * cnn / cnn_nofft: separate file ``{label}_cnn[_nofft]_weights``.
#   * ara: ``ara_front_end_weights`` (or ``{label}_ara_weights``); a trained
#     ARA+MDX checkpoint carries the frozen ARA too. Keras saved it as
#     [MDX trainable, MDX non-trainable, ARA (all)], which
#     :meth:`AblationReceiver.load_tf_weights` accepts besides MDX alone.
#     No such checkpoint was available to verify against.

import torch
from sionna.phy.mapping import Demapper
from sionna.phy.utils import expand_to_rank, flatten_last_dims, insert_dims
from torch import nn

from .md_rx import CGNN as MDXCGNN
from .md_rx import MDNeuralPUSCHReceiver

# combination id -> (use MDX chnn, use MDX lmmse, use MDX bdemapper)
ABLATION_COMBOS = {
    "base": (False, False, False),
    "1": (True, False, False),
    "2": (False, True, False),
    "3": (False, False, True),
    "4": (False, True, True),
    "5": (True, True, False),
    "mdx": (True, True, True),
}

ABLATION_FRONT_ENDS = ("lsnn", "cnn", "cnn_nofft", "ara")

FRONT_END_NAMES = {"lsnn": "", "cnn": "CNN", "cnn_nofft": "CNN(no FFT)", "ara": "ARA"}

ABLATION_NAMES = {
    "base": "Ablation base: LSnn+LMMSE+Demap (control)",
    "1": "Ablation 1: MDX-CHNN+LMMSE+Demap",
    "2": "Ablation 2: LSnn+MDX-LMMSE+Demap",
    "3": "Ablation 3: LSnn+LMMSE+MDX-BDemap",
    "4": "Ablation 4: LSnn+MDX-LMMSE+MDX-BDemap",
    "5": "Ablation 5: MDX-CHNN+MDX-LMMSE+Demap",
    "mdx": "Ablation mdx: full MDX",
}


def classical_lmmse(y, h_hat, s, active_tx_x, diag_load=1e-5):
    r"""Classical MMSE equaliser in MDX's layout (MDX's LMMSE with its three
    learned scalars at unity), Cholesky with relative diagonal loading.

    y [B, F, T, A] complex; h_hat [B, Ntx, F, T, 2A] float;
    s [B, F, T, A, A] complex; active_tx_x [B, Ntx, 1, 1] complex
    -> x_hat, no_eff [B, Ntx, F, T]."""
    re, im = h_hat.chunk(2, dim=-1)
    h_c = torch.complex(re, im).permute(0, 2, 3, 4, 1)              # [B, F, T, A, Ntx]
    cdt = h_c.dtype
    eps = 1e-5
    s = (torch.relu(s.real) + eps).to(cdt)
    g = h_c @ h_c.mH + s
    n_r = g.shape[-1]
    eye = torch.eye(n_r, dtype=cdt, device=g.device)
    load = diag_load * g.diagonal(dim1=-2, dim2=-1).real.mean(-1)
    g = g + load.to(cdt)[..., None, None] * eye
    g = (g + g.mH) / 2
    g_inv = torch.cholesky_solve(eye.expand_as(g), torch.linalg.cholesky(g))
    gh = h_c.mH @ g_inv                                             # [.., Ntx, A]
    gy = (gh @ y.unsqueeze(-1)).squeeze(-1)
    d = (gh @ h_c).diagonal(dim1=-2, dim2=-1)
    nz = d != 0
    x_hat = torch.where(nz, gy / torch.where(nz, d, torch.ones_like(d)), torch.zeros_like(gy))
    d = d.real
    nz = d != 0
    no_eff = torch.where(nz, 1. / torch.where(nz, d, torch.ones_like(d)),
                         torch.zeros_like(d)) - 1.
    no_eff = torch.relu(no_eff) + eps
    x_hat = x_hat.permute(0, 3, 1, 2)
    no_eff = no_eff.permute(0, 3, 1, 2)
    return active_tx_x * x_hat, no_eff


class ClassicalDemapper(nn.Module):
    """Sionna demapper in MDX's layout (the same computation as BDemapper)."""

    def __init__(self, num_bits_per_symbol, demapping_type="maxlog", **kwargs):
        super().__init__()
        self._demapper = Demapper(demapping_type, "qam", int(num_bits_per_symbol),
                                  hard_out=False)

    def forward(self, inputs):
        x, no = inputs
        llrs = self._demapper(flatten_last_dims(x, 2), flatten_last_dims(no, 2))
        return llrs.reshape(*x.shape, -1)


class AblationCGNN(MDXCGNN):
    """MDX CGNN with each stage independently swappable. Never constructed:
    :class:`AblationReceiver` retypes the built CGNN, so the parameters and
    their order are those of MDX."""

    _use_chnn = True
    _use_mdx_lmmse = True
    _use_mdx_bdemap = True
    # LATENCY TOOLING ONLY -- leave False for any accuracy run (see TF module)
    _skip_unused_lmmse_init = False

    def _demap(self, idx, x_hat, no_eff):
        if self._use_mdx_bdemap:
            return self._bdemapper[idx]([x_hat, no_eff])
        return self._cls_demappers[idx]([x_hat, no_eff])

    def _equalize(self, i, y, h_hat, active_tx_x, s, mcs_ue_mask):
        if self._use_mdx_lmmse:
            return self._lmmse[i]([y, h_hat, active_tx_x, s], mcs_ue_mask)
        return classical_lmmse(y, h_hat, s, active_tx_x)

    def forward(self, inputs):
        y, pe, h_hat, active_tx, mcs_ue_mask, no, err_var = inputs
        active_tx_h = expand_to_rank(active_tx, h_hat.dim(), axis=-1)
        h_ls = h_hat
        pilot_mask = self._pilot_mask
        active_tx_x = expand_to_rank(active_tx, 4, axis=-1).to(torch.complex64)
        re, im = y.chunk(2, dim=-1)
        y = torch.complex(re, im)
        batch_size, num_rx_ant = y.shape[0], y.shape[-1]
        err_var_ = torch.diag_embed(err_var.squeeze(1)).to(y.dtype)
        no_ = expand_to_rank(no, 2, -1).expand(batch_size, num_rx_ant)
        no_ = torch.diag_embed(insert_dims(no_, 2, 1)).to(y.dtype)
        s = no_ + err_var_

        x_hat = torch.zeros(h_hat.shape[:-1], dtype=torch.complex64, device=y.device)
        no_eff = None
        # MDX's _lmmse_init: the x_hat feeding the data-aided LS (caveat 3)
        if self._use_chnn or not self._skip_unused_lmmse_init:
            x_hat, no_eff = self._lmmse_init([y, h_hat, active_tx_x, s], mcs_ue_mask)

        if not self._use_chnn and any(
                isinstance(p, nn.parameter.UninitializedParameter)
                for p in self._chnn.parameters()):
            # bypassed CHNN: build its lazy layers once (output discarded) so
            # the full MDX checkpoint loads strictly
            with torch.no_grad():
                xi = x_hat
                for i in range(len(self._chnn)):
                    hd_res = self._ls([y, xi, pilot_mask, h_hat], res=True)
                    hd = self._ls([y, xi, pilot_mask, h_hat], res=False)
                    self._chnn[i]([h_hat, hd_res, hd, pe, active_tx_h], mcs_ue_mask=mcs_ue_mask)

        llrs, h_hats, h_tildes, x_hats = [], [], [], []
        for i in range(self._num_it):
            if self._use_chnn:                                    # stage [a]
                h_d_res = self._ls([y, x_hat, pilot_mask, h_hat], res=True)
                h_d = self._ls([y, x_hat, pilot_mask, h_hat], res=False)
                h_hat, h_tilde = self._chnn[i]([h_hat, h_d_res, h_d, pe, active_tx_h],
                                               mcs_ue_mask=mcs_ue_mask)
            else:
                h_hat, h_tilde = h_ls, h_ls
            x_hat, no_eff = self._equalize(i, y, h_hat, active_tx_x, s, mcs_ue_mask)  # [b]
            if self._training or i == self._num_it - 1:
                h_hats.append(h_hat)
                h_tildes.append(h_tilde)
                x_hats.append(x_hat)
                llrs.append([self._demap(idx, x_hat, no_eff)                      # [c]
                             for idx in range(self._num_mcss_supported)])
        return llrs, h_hats, x_hats, no_eff, h_tildes


class AblationReceiver(MDNeuralPUSCHReceiver):
    r"""MDX with each of its three stages independently swappable;
    ``sys_parameters.ablation_combo`` selects the combination,
    ``sys_parameters.ablation_front_end`` the initial estimator."""

    def __init__(self, sys_parameters, training=False, **kwargs):
        super().__init__(sys_parameters, training, **kwargs)
        sp = sys_parameters
        front_end = str(getattr(sp, "ablation_front_end", "lsnn"))
        assert front_end in ABLATION_FRONT_ENDS, (
            f"Unknown ablation_front_end {front_end!r}; expected one of "
            f"{list(ABLATION_FRONT_ENDS)}")
        self._front_end = front_end
        rg = sp.transmitters[0].resource_grid
        pc = sp.pusch_configs[0][0]
        dmrs = dict(dmrs_length=pc.dmrs.length,
                    dmrs_additional_position=pc.dmrs.additional_position,
                    num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data)
        if front_end == "ara":
            from .ara_estimator import ARAChannelEstimator
            self._ls_est = ARAChannelEstimator(
                resource_grid=rg, **dmrs,
                base_channels=getattr(sp, "ara_base_channels", 16),
                dropout_rate=getattr(sp, "ara_dropout_rate", 0.0),
                use_attention=getattr(sp, "ara_use_attention", True))
        elif front_end != "lsnn":
            from .cnn_estimator import CNNChannelEstimator
            self._ls_est = CNNChannelEstimator(resource_grid=rg, **dmrs,
                                               do_fft=(front_end == "cnn"))

        combo = str(getattr(sp, "ablation_combo", "mdx"))
        assert combo in ABLATION_COMBOS, (
            f"Unknown ablation_combo {combo!r}; expected one of {sorted(ABLATION_COMBOS)}")
        self._combo = combo
        self._use_chnn, self._use_mdx_lmmse, self._use_mdx_bdemap = ABLATION_COMBOS[combo]
        # combo "mdx" keeps MDX's own CGNN.forward (needed for training too)
        if combo == "mdx":
            return
        cgnn = self._neural_rx._cgnn
        cgnn.__class__ = AblationCGNN
        cgnn._use_chnn = self._use_chnn
        cgnn._use_mdx_lmmse = self._use_mdx_lmmse
        cgnn._use_mdx_bdemap = self._use_mdx_bdemap
        cgnn._cls_demappers = nn.ModuleList(       # no parameters: order unchanged
            [ClassicalDemapper(n, sp.demapping_type) for n in cgnn._num_bits_per_symbol])

    @property
    def combo(self):
        return self._combo

    @property
    def front_end(self):
        return self._front_end

    @property
    def front_end_net(self):
        """The learned front-end network (weights target), or None for lsnn."""
        if self._front_end == "ara":
            return self._ls_est._ara
        if self._front_end in ("cnn", "cnn_nofft"):
            return self._ls_est._cnn
        return None

    @property
    def combo_name(self):
        base = ABLATION_NAMES[self._combo]
        if self._front_end == "lsnn":
            return base
        tag = FRONT_END_NAMES[self._front_end]
        return base.replace("LSnn", tag) if "LSnn" in base else f"{base} [{tag} front end]"

    def load_tf_weights(self, path):
        """The MDX checkpoint; for the ARA front end it may also carry the
        frozen ARA weights after MDX's (see the module header)."""
        from rxlab.weights.tf_convert import (TFWeightError, assign_tf_weights, keras_order,
                                              read_tf_weights)
        p = str(path)
        w = read_tf_weights(p)
        if isinstance(w, dict):
            w = w["md_neural_pusch_receiver"]
        cgnn = self._neural_rx._cgnn
        n_cgnn = len(keras_order(cgnn))
        if len(w) == n_cgnn:
            return assign_tf_weights(cgnn, w)
        net = self.front_end_net
        if self._front_end == "ara" and len(w) == n_cgnn + len(keras_order(net)):
            return assign_tf_weights(cgnn, w[:n_cgnn]) + assign_tf_weights(net, w[n_cgnn:])
        raise TFWeightError(f"{p}: {len(w)} arrays; MDX CGNN has {n_cgnn}"
                            + (f", ARA {len(keras_order(net))}" if self._front_end == "ara"
                               else ""))
