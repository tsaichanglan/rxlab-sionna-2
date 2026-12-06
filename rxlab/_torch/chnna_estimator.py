# CHNN-A: MDX's channel-estimation network (md_rx.py CHNN / ResBlock) with
# only the upper ResBlock branch, used as a stand-alone channel estimator.
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/chnna_estimator.py; see that module
# for the design. In short:
#
#   LS at the DMRS -> linear interpolation (PUSCHLSChannelEstimator, "lin")
#   -> MDX CHNN, 4 ResBlocks, branch A (h_hat) only, positional encoding pe_type 3
#   -> LMMSE equaliser (baseline_rx.py)
#
# Weight order: TF ResBlockA never calls ``_BN1`` (the branch-B input norm), so
# Keras never builds it and the h5 file has no weights for it. The torch
# ResBlockA therefore drops ``_BN1``, which keeps the positional TF -> torch
# weight conversion strict.

import torch
from sionna.phy.nr import PUSCHLSChannelEstimator

from .md_rx import CHNN, ResBlock, nearest_pilot_distance


class ResBlockA(ResBlock):
    """MDX ResBlock, upper branch (h_hat) only. ``h2`` (branch B, h_dres) is
    accepted for CHNN's call signature and ignored."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._input_norm:
            del self._BN1

    def forward(self, h1, h2, pe):
        # h1 [B', F, T, A, 2]; pe [B', F, T, pe_k0]
        h = h1
        if self._input_norm:
            h = self._BN(h)
        if self._input_relu:
            h = torch.relu(h)
        nb, F, T, A, C = h.shape
        pe = self._input_vert_pe[0](self._input_horz_pe[0](pe))       # [B', F, T, k]
        z = h.permute(0, 3, 1, 2, 4).reshape(nb * A, F, T, C)
        z = self._input_vert_h[0](self._input_horz_h[0](z))
        z = z.reshape(nb, A, F, T, self._num_units) + pe.unsqueeze(1)
        z = torch.relu(z).reshape(nb * A, F, T, self._num_units)
        o = self._outpt_vert_h[0](self._outpt_horz_h[0](z))
        return o.reshape(nb, A, F, T, 2).permute(0, 2, 3, 1, 4), []


class CHNNA(CHNN):
    """MDX CHNN with ResBlockA blocks and a single skip connection."""

    def __init__(self, num_rx_ant, num_units_init=(8, 8, 8, 8), pe_d=4, num_units_agg=None,
                 name_suffix="A", **kwargs):
        if num_units_agg is None:
            # [0]: one (12, 14) skip multiplier per ResBlock; [3]: no h_dres
            # skip; [9]: no per-MCS multiplier
            num_units_agg = [[3], [2], [2], [0], [0], [0], [1], [0], [1], [1]]
        super().__init__(num_units_state=None, arch="res_blocks", num_rx_ant=num_rx_ant,
                         name_suffix=name_suffix, pe_k0=pe_d, pe_type=3, d_s=1,
                         num_units_init=list(num_units_init), num_units_agg=num_units_agg,
                         num_mcs=1, **kwargs)
        # replace the blocks. Keras moves a reassigned attribute to the end of
        # its tracking list; torch keeps the slot. _res_blocks is CHNN's last
        # sublayer either way, so the weight order matches
        self._res_blocks = torch.nn.ModuleList([
            ResBlockA(k, num_rx_ant, name_suffix=f"_{i}", h_k0=self._h_k0, pe_k0=pe_d,
                      pe_type=3, input_relu=i > 0, input_norm=i > 0, num_skip_connections=1)
            for i, k in enumerate(num_units_init)])


class CHNNAChannelEstimator(PUSCHLSChannelEstimator):
    r"""LS + linear interpolation refined by MDX's CHNN, branch A only
    (system ``baseline_chnna_lmmse``). Returns the refined h_hat and the
    LS+linear err_var. ``prb_pe`` is ``Parameters.PE`` ([12, 14, 2])."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, num_rx_ant, max_num_tx, prb_pe,
                 num_units_init=(8, 8, 8, 8), **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        num_sc = resource_grid.num_effective_subcarriers
        prb = torch.as_tensor(prb_pe, dtype=torch.float32)
        prb = prb[None, None].expand(max_num_tx, num_sc // 12, 12, 14, 2)
        prb = prb.reshape(max_num_tx, num_sc, 14, 2)
        npd = torch.as_tensor(nearest_pilot_distance(resource_grid, max_num_tx),
                              dtype=torch.float32)
        self.register_buffer("_pe", torch.cat([prb, npd], -1).to(self.device),
                             persistent=False)
        self._chnn = CHNNA(num_rx_ant, num_units_init=num_units_init).to(self.device)

    def refine(self, h_hat):
        """h_hat [B, 1, A, T, 1, O, F] complex -> same shape, refined."""
        num_tx = h_hat.shape[3]
        h = h_hat[:, 0, :, :, 0].permute(0, 2, 4, 3, 1)               # [B, T, F, O, A]
        h = torch.cat([h.real, h.imag], dim=-1).to(torch.float32)
        active_tx_h = torch.ones(h.shape[0], num_tx, 1, 1, 1, dtype=h.dtype, device=h.device)
        # h2 / h3 (branch B) are unused by ResBlockA; h stands in for shapes
        h, _ = self._chnn([h, h, h, self._pe[:num_tx], active_tx_h])
        re, im = h.chunk(2, dim=-1)
        h = torch.complex(re, im).permute(0, 4, 1, 3, 2)              # [B, A, T, O, F]
        return h[:, None, :, :, None].to(h_hat.dtype)

    def call(self, y, no):
        h_hat, err_var = super().call(y, no)
        return self.refine(h_hat), err_var
