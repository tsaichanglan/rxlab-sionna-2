"""Geo config files: the point cloud of buildings/obstacles around one BS.

A geo config is a YAML file (``assets/config/geo/<name>.yaml``)::

    name: munich_00
    columns: [x, y, height, conductivity, permittivity]
    points:
    - [35.2, -12.0, 4.5, 0.0175, 7.07]
    ...
    site: {...}        # optional: where the ray tracer puts this BS (rxlab.data.rt)

Every point is ``(x, y, height, sigma, eps)``, Eq. (4) of ChannelFM-GT
(arXiv:2612.12853) without the thickness. Positions are in metres **relative to
the base station**: the BS antenna is the origin, x points along the array
boresight, y to its left, and ``height`` is measured from the antenna (points
below it are negative). sigma is in S/m, eps is the relative permittivity.

Framework-neutral: must not import torch or Sionna.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["GEO_COLUMNS", "GeoConfig", "load_geo_config", "save_geo_config",
           "at_frequency"]

GEO_COLUMNS = ("x", "y", "height", "conductivity", "permittivity")


@dataclass
class GeoConfig:
    name: str
    points: np.ndarray                     # [N_pc, 5] float32, GEO_COLUMNS
    site: dict = field(default_factory=dict)


def _check(points, where):
    p = np.asarray(points, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != len(GEO_COLUMNS) or len(p) == 0:
        raise ValueError(f"{where}: points must be [N_pc, 5] {GEO_COLUMNS}, got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError(f"{where}: points contain NaN or Inf")
    if (p[:, 3] < 0).any():
        raise ValueError(f"{where}: negative conductivity")
    if (p[:, 4] < 1).any():
        raise ValueError(f"{where}: relative permittivity below 1")
    return p


def load_geo_config(path) -> GeoConfig:
    import yaml
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"geo config {path} not found (see `rxlab geo --help`)")
    with open(path) as f:
        d = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(d, dict) or "points" not in d:
        raise ValueError(f"{path}: no 'points'")
    cols = tuple(d.get("columns", GEO_COLUMNS))
    if cols != GEO_COLUMNS:
        raise ValueError(f"{path}: columns must be {list(GEO_COLUMNS)}, got {list(cols)}")
    return GeoConfig(str(d.get("name", path.stem)), _check(d["points"], path),
                     dict(d.get("site") or {}))


def save_geo_config(path, geo: GeoConfig):
    import yaml
    p = _check(geo.points, geo.name)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("# x along the array boresight, y to its left, height: metres from the BS antenna\n")
        yaml.safe_dump({"name": geo.name, "columns": list(GEO_COLUMNS), "site": geo.site}, f,
                       sort_keys=False, default_flow_style=None)
        f.write("points:\n")
        for r in p:
            f.write("- [" + ", ".join(repr(float(f"{v:.5g}")) for v in r) + "]\n")


# ITU-R P.2040 materials of Sionna's scenes: eps -> (c, d) of sigma = c f_GHz^d. Their
# eps does not depend on the frequency; metal (eps 1) has a fixed sigma.
_ITU = {7.074: (0.0055, 0.9262), 1.99: (0.0047, 1.0718), 3.91: (0.0238, 0.16),
        5.24: (0.0462, 0.7822)}


def at_frequency(geo: GeoConfig, frequency) -> GeoConfig:
    """The same site and points with the material conductivities of another carrier."""
    f0, f1 = geo.site["frequency"] / 1e9, float(frequency) / 1e9
    p = geo.points.astype(np.float64)
    done = p[:, 4] == 1.0
    for eps, (c, d) in _ITU.items():
        m = np.isclose(p[:, 4], eps, atol=1e-3)
        if not np.allclose(p[m, 3], c * f0 ** d, rtol=2e-3):
            raise ValueError(f"{geo.name}: conductivity of eps = {eps} is not ITU-R P.2040 "
                             f"at {f0:g} GHz")
        p[m, 3] = c * f1 ** d
        done |= m
    if not done.all():
        raise ValueError(f"{geo.name}: unknown materials, eps = {sorted(set(p[~done, 4]))}")
    return GeoConfig(geo.name, p.astype(np.float32), dict(geo.site, frequency=float(frequency)))
