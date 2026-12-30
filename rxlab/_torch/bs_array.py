"""BS panel array with analogue subarrays (config option ``bs_array``).

The ray tracer stores each path once, for one dual-polarised reference element at
the panel centre, with its direction at the BS. :class:`BSArray` then applies the
panel as plane-wave phases, which is what Sionna RT does itself for
``synthetic_array=True``. One trace therefore serves any panel with the same
element pattern.

TRX order: polarisation (slowest), row from the top, column (fastest).
``sionna.rt.PlanarArray`` numbers its elements differently (row fastest). Directions are unit vectors in the BS frame: x along the
boresight, y to its left, z up.
"""

import math

import torch

__all__ = ["BSArray"]

_KEYS = {"num_rows", "num_cols", "polarization", "vertical_spacing", "horizontal_spacing",
         "pattern", "subarray_rows", "downtilt_deg"}


class BSArray:
    """``num_rows`` x ``num_cols`` elements per polarisation; each TRX drives
    ``subarray_rows`` vertically adjacent elements of one polarisation with a fixed
    electrical downtilt and unit total power. Spacings are in wavelengths."""

    def __init__(self, num_rows, num_cols, polarization="cross", vertical_spacing=0.5,
                 horizontal_spacing=0.5, pattern="tr38901", subarray_rows=1,
                 downtilt_deg=0.0):
        if polarization not in ("cross", "VH"):
            raise ValueError("bs_array needs a dual polarisation: 'cross' or 'VH'")
        if num_rows % subarray_rows:
            raise ValueError(f"{num_rows} rows cannot be split into subarrays of "
                             f"{subarray_rows}")
        self.polarization, self.pattern = polarization, pattern
        self.num_elements = 2 * num_rows * num_cols
        self.trx_rows, self.trx_cols = num_rows // subarray_rows, int(num_cols)
        self.num_trx = 2 * self.trx_rows * self.trx_cols
        z = vertical_spacing * ((num_rows - 1) / 2 - torch.arange(num_rows).double())
        self._z = z.reshape(self.trx_rows, subarray_rows)
        self._y = horizontal_spacing * (torch.arange(num_cols).double() - (num_cols - 1) / 2)
        local = self._z - self._z.mean(1, keepdim=True)
        steer = 2 * math.pi * local * math.sin(math.radians(downtilt_deg))
        self._w = torch.polar(torch.full_like(steer, subarray_rows ** -0.5), steer)

    @classmethod
    def from_config(cls, d, num_rx_antennas=None):
        """``num_rx_antennas``: number of TRX to check; None with a ``fronthaul`` option,
        where the receiver sees fewer streams than TRX."""
        unknown = set(d) - _KEYS
        if unknown:
            raise KeyError(f"unknown bs_array option(s): {sorted(unknown)}")
        arr = cls(**d)
        if num_rx_antennas is not None and arr.num_trx != num_rx_antennas:
            raise ValueError(f"bs_array has {arr.num_trx} TRX, but num_rx_antennas = "
                             f"{num_rx_antennas}")
        return arr

    def response(self, d):
        """Directions ``d`` [..., 3] -> [..., num_trx / 2] complex64, the same for both
        polarisations (their patterns are in the path coefficients)."""
        x = d.double()
        dev = x.device
        rows = torch.exp(2j * math.pi * x[..., 2, None, None] * self._z.to(dev))
        rows = (rows * self._w.to(dev)).sum(-1)                     # [..., trx_rows]
        cols = torch.exp(2j * math.pi * x[..., 1, None] * self._y.to(dev))
        return (rows[..., :, None] * cols[..., None, :]).flatten(-2).to(torch.complex64)

    def apply(self, a, d):
        """``a`` [..., 2, ntx, P] of the reference element, ``d`` [..., P, 3]
        -> [..., num_trx, ntx, P]."""
        r = self.response(d).transpose(-1, -2)                      # [..., trx/2, P]
        return (a[..., :, None, :, :] * r[..., None, :, None, :]).flatten(-4, -3)
