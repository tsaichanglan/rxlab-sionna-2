"""Joint space-time-frequency LMMSE channel estimation from the raw DMRS.

The LMMSE baseline (:class:`rxlab._torch.lmmse.LMMSEInterpolator`) filters space,
frequency and time one after the other, starting from despread LS estimates. It treats
the two copies of every despread estimate as independent, and ignores what is left of
the other user of the CDM group when the channel varies between their pilots.

Here all users and antennas are estimated at once. With the covariance
``R_space (x) R_time (x) R_freq`` for every user, the observations at the pilot REs are

    y[a, k] = sum_v p_v[k] h_v[a, k] + n,   Cov(y) = R_space (x) C + no I,
    C = sum_v D_v R_tf D_v^H,

so the eigenvectors of ``R_space`` and ``C`` diagonalise the problem for every ``no`` and
the exact LMMSE filter costs two small matrix products. It is the best linear estimator
for these (product-form, average) covariances, not for the channel of one site or UE.
"""

import torch

from .noise_est import _pilot_grid

__all__ = ["JointLMMSEEstimator"]


class JointLMMSEEstimator(torch.nn.Module):
    """``(y [B, 1, A, S, F], no scalar or [B])`` -> ``h_hat``, ``err_var``
    [B, 1, A, T, 1, S, F], the interface of Sionna's PUSCH channel estimators."""

    def __init__(self, pilot_pattern, cov_time, cov_freq, cov_space):
        super().__init__()
        x, _, _ = _pilot_grid(pilot_pattern)                       # [T, 1, S, F]
        if x.shape[1] != 1:
            raise ValueError("one layer per user only")
        t, _, s, f = x.shape
        self._grid = (t, s, f)

        def cov(m, n, unit):
            m = torch.as_tensor(m).cpu().to(torch.complex128)[:n, :n]
            if m.shape != (n, n):
                raise ValueError(f"covariance {tuple(m.shape)} is smaller than {n}")
            m = (m + m.mH) / 2
            return m / m.diagonal().real.mean() if unit else m
        r_tf = torch.kron(cov(cov_time, s, True), cov(cov_freq, f, True))     # [SF, SF]
        r_s = cov(cov_space, torch.as_tensor(cov_space).shape[0], False)
        self.register_buffer("cov_space", r_s, persistent=False)
        p = torch.from_numpy(x).to(torch.complex128).reshape(t, s * f)
        self._groups = []                                          # users on the same REs
        for v in range(t):
            on = p[v] != 0
            if any(v in g for g in self._groups):
                continue
            g = [w for w in range(t) if torch.equal(p[w] != 0, on)]
            for w in set(range(t)) - set(g):
                if ((p[w] != 0) & on).any():
                    raise ValueError("DMRS of different CDM groups overlap")
            i = len(self._groups)
            re = on.nonzero().ravel()
            pg = p[g][:, re]                                       # [users, K]
            r = r_tf[re][:, re]
            mu, vec = torch.linalg.eigh((pg[:, :, None] * pg[:, None].conj()).sum(0) * r)
            gain = (r_tf[:, re][None] * pg.conj()[:, None]) @ vec  # [users, SF, K]
            self._groups.append(g)
            self.register_buffer(f"_re{i}", re, persistent=False)
            self.register_buffer(f"_mu{i}", mu.clamp_min(0).float(), persistent=False)
            self.register_buffer(f"_vec{i}", vec.to(torch.complex64), persistent=False)
            self.register_buffer(f"_gain{i}", gain.to(torch.complex64), persistent=False)
        self.register_buffer("_diag_tf", r_tf.diagonal().real.float(), persistent=False)
        self._eig = None

    def _space(self, cov):
        """lam [B or 1, A], u [B or 1, A, A], prior variance [B or 1, A, SF]."""
        if cov is None and self._eig is not None and self._eig[0].device == self.cov_space.device:
            return self._eig
        r = self.cov_space[None] if cov is None else cov.to(torch.complex128)
        lam, u = torch.linalg.eigh((r + r.mH) / 2)
        out = (lam.clamp_min(0).float(), u.to(torch.complex64),
               r.diagonal(dim1=1, dim2=2).real.float()[:, :, None] * self._diag_tf)
        if cov is None:
            self._eig = out
        return out

    def forward(self, y, no, cov_space=None):
        """``cov_space`` [B, A, A]: spatial covariance per slot (receive beams that change
        from slot to slot) in place of the one given at construction."""
        lam, u, prior = self._space(cov_space)
        b, rx, a = y.shape[:3]
        t, s, f = self._grid
        if rx != 1 or a != lam.shape[1] or y.shape[3:] != (s, f):
            raise ValueError(f"unexpected received grid {tuple(y.shape)}")
        no = torch.as_tensor(no, dtype=torch.float32, device=y.device)
        no = no.reshape(-1, 1, 1)                                  # [B or 1, 1, 1]
        y = y[:, 0].flatten(2)                                     # [B, A, SF]
        h = y.new_zeros(b, a, t, s * f)
        ev = prior.new_zeros(max(len(no), len(lam)), a, t, s * f)
        for i, g in enumerate(self._groups):
            re, mu, vec, gain = (getattr(self, f"_{n}{i}") for n in ("re", "mu", "vec", "gain"))
            z = u.mH @ y[:, :, re] @ vec.conj()                    # [B, A, K], uncorrelated
            w = lam[:, :, None] / (lam[:, :, None] * mu + no)
            for j, user in enumerate(g):
                h[:, :, user] = u @ ((w * z) @ gain[j].mT)
                red = (lam[:, :, None] * w) @ gain[j].abs().square().mT
                ev[:, :, user] = prior - u.abs().square() @ red
        ev = ev.clamp_min(0.).expand(b, -1, -1, -1)
        return h.reshape(b, 1, a, t, 1, s, f), ev.reshape(b, 1, a, t, 1, s, f)
