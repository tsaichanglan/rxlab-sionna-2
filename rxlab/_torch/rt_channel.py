"""Site-specific uplink channel from stored ray-tracing paths (``channel_type = 'RT'``).

Same interface as Sionna's ``OFDMChannel(add_awgn=True, return_channel=True)``:
``y, h = channel(x, no)``. Each call draws one BS site and, per batch entry and
user, a random UE of that site with a random velocity (Doppler per path).
Path loss is removed: each link has unit average power per antenna pair.

``current_site`` is the index of the site of the last call; ``clouds[i]`` is the
point cloud of its geo config.

With ``bs_array`` the paths come from the array-independent files of
:mod:`rxlab.data.street`, the panel is applied here, and the users of a slot are
always different UEs.

With ``fronthaul`` the receiver gets beam streams instead of the TRX
(:mod:`rxlab._torch.fronthaul`): ``y`` and ``h`` have ``num_rx_ant`` = ``num_streams``
antennas, and ``beams`` holds the beams of the last call. ``keep_full = True`` also keeps
``full = (y, h)`` of all TRX, with the same noise.
"""

import math

import numpy as np
import torch
from sionna.phy import SPEED_OF_LIGHT, Block
from sionna.phy.channel import ApplyOFDMChannel, cir_to_ofdm_channel, subcarrier_frequencies

__all__ = ["RTChannel"]


class RTChannel(Block):
    def __init__(self, geo_paths, resource_grid, num_rx_ant, num_tx_ant, carrier_frequency,
                 min_speed=0.0, max_speed=0.0, bs_array=None, fronthaul=None,
                 precoder=None, ray_tracing=None, **kwargs):
        super().__init__(**kwargs)
        from rxlab.config.geo import load_geo_config
        from rxlab.data.rt import paths_file
        self._array = self.reduction = self.beams = self.full = None
        self.keep_full = False
        self._precoder = precoder           # [T, ntx, L], what the SRS energy is seen through
        if fronthaul is not None and bs_array is None:
            raise ValueError("fronthaul needs bs_array")
        if ray_tracing is not None and bs_array is None:
            raise ValueError("ray_tracing needs bs_array")
        if bs_array is not None:
            from rxlab._torch.bs_array import BSArray
            from rxlab.data.street import load_paths
            self._array = BSArray.from_config(bs_array, None if fronthaul else num_rx_ant)
            if fronthaul is not None:
                from rxlab._torch.fronthaul import BeamReduction
                self.reduction = BeamReduction.from_config(fronthaul, self._array)
                if self.reduction.num_streams != num_rx_ant:
                    raise ValueError(f"fronthaul has {self.reduction.num_streams} streams, but "
                                     f"num_rx_antennas = {num_rx_ant}")
        self.geo_paths = [str(p) for p in geo_paths]
        if not self.geo_paths:
            raise ValueError("channel_type 'RT' needs at least one geo config")
        self.clouds = []
        for i, gp in enumerate(self.geo_paths):
            geo = load_geo_config(gp)
            f = geo.site.get("frequency")
            if f is not None and not math.isclose(f, carrier_frequency, rel_tol=1e-3):
                raise ValueError(f"{gp} was traced at {f / 1e9:g} GHz, the config uses "
                                 f"{carrier_frequency / 1e9:g} GHz")
            self.clouds.append(torch.from_numpy(geo.points))
            if self._array is not None:
                d = load_paths(gp, self._array, carrier_frequency, num_tx_ant, ray_tracing)
                a, tau, k, u = (torch.from_numpy(d[n]) for n in ("a", "tau", "k", "d"))
                pw = torch.cat([self._array.apply(x.to(self.device), y.to(self.device))
                                .abs().square().sum(-1).mean((1, 2))
                                for x, y in zip(a.split(500), u.split(500))])
                a = a / pw.sqrt().cpu()[:, None, None, None]
                for n, v in (("a", a), ("tau", tau), ("k", k), ("d", u)):
                    self.register_buffer(f"_{n}{i}", v.to(self.device), persistent=False)
                continue
            fn = paths_file(gp, num_rx_ant)
            if not fn.exists():
                raise FileNotFoundError(f"{fn} not found; run `rxlab geo {gp} "
                                        f"--num-rx-ant {num_rx_ant} --num-tx-ant {num_tx_ant}`")
            with np.load(fn) as d:
                a, tau, k = (torch.from_numpy(d[n]) for n in ("a", "tau", "k"))
            if a.shape[1:3] != (num_rx_ant, num_tx_ant):
                raise ValueError(f"{fn}: antennas {tuple(a.shape[1:3])}, the config needs "
                                 f"{(num_rx_ant, num_tx_ant)}")
            a = a / a.abs().square().sum(-1).mean((1, 2)).sqrt()[:, None, None, None]
            for n, v in (("a", a), ("tau", tau), ("k", k)):
                self.register_buffer(f"_{n}{i}", v.to(self.device), persistent=False)
        rg = resource_grid
        self._t_sym = float(rg.ofdm_symbol_duration)
        self._freqs = subcarrier_frequencies(rg.fft_size, rg.subcarrier_spacing)
        self._speed = (float(min_speed), float(max_speed))
        self._wavelength = SPEED_OF_LIGHT / float(carrier_frequency)
        self._apply_channel = ApplyOFDMChannel()
        self.current_site = 0

    def call(self, x, no):
        b, t, _, s, _ = x.shape
        dev = x.device
        i = self.current_site = int(torch.randint(len(self.geo_paths), ()))
        a, tau, k = (getattr(self, f"_{n}{i}") for n in ("a", "tau", "k"))
        if self._array is None:
            ue = torch.randint(a.shape[0], (b, t), device=dev)
        else:                                                # t different UEs per slot
            ue = torch.rand(b, a.shape[0], device=dev).topk(t).indices
        a, tau, k = a[ue], tau[ue], k[ue]                    # [B,T,A,ntx,P] [B,T,P] [B,T,P,3]
        if self._array is not None:
            a = self._array.apply(a, getattr(self, f"_d{i}")[ue])
        lo, hi = self._speed
        v = lo + (hi - lo) * torch.rand(b, t, 1, device=dev)
        phi = 2 * math.pi * torch.rand(b, t, 1, device=dev)
        fd = v * (k[..., 0] * phi.cos() + k[..., 1] * phi.sin()) / self._wavelength
        if self.reduction is not None:
            self.beams = self._select(a, tau, fd, no)
        time = torch.arange(s, device=dev) * self._t_sym
        a = a[..., None] * torch.exp(2j * math.pi * fd[..., None] * time)[:, :, None, None]
        h = cir_to_ofdm_channel(self._freqs, a.permute(0, 2, 1, 3, 4, 5).unsqueeze(1),
                                tau.unsqueeze(1))            # [B,1,A,T,ntx,S,F]
        y = self._apply_channel(x, h, no)
        if self.reduction is None:
            return y, h
        self.full = (y, h) if self.keep_full else None
        return self.reduction.reduce(y, self.beams), self.reduction.reduce(h, self.beams)

    def _select(self, a, tau, fd, no):
        """Beams of every slot from the SRS sent ``srs_delay`` before it."""
        a = a * torch.exp(-2j * math.pi * fd * self.reduction.srs_delay)[:, :, None, None]
        f = self._freqs.to(tau)[::2]
        h = a @ torch.exp(-2j * math.pi * tau[..., None] * f).to(a)[:, :, None]  # [B,T,A,ntx,F]
        if self._precoder is None:
            h = h.transpose(3, 4).flatten(3)
        else:
            h = torch.einsum("btanf,tnl->batlf", h, self._precoder.to(h)).transpose(1, 2)
            h = h.flatten(3)
        return self.reduction.select(h.transpose(1, 2), no)
