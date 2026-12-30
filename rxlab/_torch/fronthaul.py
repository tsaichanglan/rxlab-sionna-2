"""Receive beams between RU and DU (config option ``fronthaul``).

The RU combines the panel's TRX to ``num_streams`` streams, ``y_s = W^H y``, and only
those reach the DU, which estimates the effective channel ``W^H H P`` (streams x layers).

W are orthonormal 2-D DFT beams over the TRX rows and columns, so the noise stays white.
Per slot, ``num_streams / 2`` beam directions are chosen, each with both polarisations,
for all users of the slot together and the whole band. The choice uses a noisy, outdated
sounding (SRS) of the same users, every second subcarrier: each user's received energy per
beam is divided by its total, so every user counts the same.

Stream order: polarisation (slowest), then the chosen beams by index (row beam slowest,
column beam fastest). The DU knows the beams: ``RTChannel.beams``, [B, num_streams / 2].
"""

import torch

__all__ = ["BeamReduction"]

_KEYS = {"num_streams", "srs_delay", "srs_snr_offset_db"}


class BeamReduction:
    """``srs_delay``: age of the SRS in seconds; ``srs_snr_offset_db``: SNR of the SRS per
    resource element relative to the PUSCH (e.g. processing gain of a wider sounding)."""

    def __init__(self, trx_rows, trx_cols, num_streams, srs_delay=5e-3, srs_snr_offset_db=0.0):
        n = trx_rows * trx_cols
        if num_streams % 2 or not 2 <= num_streams <= 2 * n:
            raise ValueError(f"num_streams must be even and at most {2 * n}, got {num_streams}")
        self.num_trx, self.num_streams = 2 * n, int(num_streams)
        self.srs_delay, self.srs_snr_offset_db = float(srs_delay), float(srs_snr_offset_db)

        def dft(m):
            return torch.fft.fft(torch.eye(m, dtype=torch.complex128), norm="ortho")
        # [num_trx, num_trx], column = beam
        self._d = torch.block_diag(*[torch.kron(dft(trx_rows), dft(trx_cols))] * 2)

    @classmethod
    def from_config(cls, d, array):
        unknown = set(d) - _KEYS
        if unknown:
            raise KeyError(f"unknown fronthaul option(s): {sorted(unknown)}")
        return cls(array.trx_rows, array.trx_cols, **d)

    def select(self, h_srs, no):
        """``h_srs`` [B, A, T, F]: true channel at the time of the SRS; ``no``: PUSCH noise
        variance, scalar or [B] -> beam indices [B, num_streams / 2], ascending."""
        no = torch.as_tensor(no, dtype=torch.float32, device=h_srs.device).reshape(-1, 1, 1, 1)
        std = (no * 10 ** (-self.srs_snr_offset_db / 10)).sqrt()
        z = h_srs + std * torch.randn_like(h_srs)
        z = torch.einsum("an,batf->bntf", self._d.to(z).conj(), z)
        e = z.abs().square().sum(-1)                                      # [B, beams, T]
        e = (e / e.sum(1, keepdim=True).clamp_min(1e-30)).sum(-1)
        e = e.unflatten(1, (2, -1)).sum(1)                                # both polarisations
        return e.topk(self.num_streams // 2, 1).indices.sort(1).values

    def weights(self, beams):
        """[B, num_trx, num_streams]"""
        i = torch.cat([beams, beams + self.num_trx // 2], 1)
        return self._d.to(beams.device).to(torch.complex64).T[i].mT

    def reduce(self, x, beams):
        """``W^H x`` over the antennas of ``x`` [B, 1, A, ...]."""
        w = self.weights(beams)
        return (w.mH @ x[:, 0].flatten(2)).reshape(len(x), 1, self.num_streams, *x.shape[3:])

    def covariance(self, r, beams):
        """``W^H R W`` [B, num_streams, num_streams] of an antenna covariance ``r``."""
        w = self.weights(beams).to(torch.complex128)
        return w.mH @ r.to(w) @ w
