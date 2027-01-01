"""UEs on the streets of a BS sector, and their paths for any panel array.

    rxlab geo geowm_64x4.cfg --map-only     # draw where the UEs would be
    rxlab geo geowm_64x4.cfg                # trace them

Uses the config's ``ue_placement`` and ``bs_array`` for every site in ``geo_config``
and ``geo_config_eval_sites``.

*Street* is the largest connected piece of open ground of the scene: no building
above it, reachable from everywhere else on the street. Closed courtyards are open
ground too, but not connected, so they are left out; squares and parks are kept
(Sionna's scenes have no street labels). Every UE has its own location, uniform over
the street area of the sector, at least ``min_spacing`` from any other, and is kept only if the BS covers it
(``min_path_gain_db``).

``assets/data/rt/<site>_paths.npz`` holds one dual-polarised reference element (at the
panel centre, with the element pattern) and the direction of every path at the BS;
:class:`rxlab._torch.bs_array.BSArray` applies the panel. UE positions go to
``<site>_ue.npz``, which only the maps read: the receiver never sees them.

``ray_tracing`` in the config (see :func:`rt_options`) sets the wall thickness and the UE
antennas. Both are stored in the file, and a config that asks for others cannot load it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rxlab.config.geo import load_geo_config, save_geo_config

__all__ = ["street_map", "place_ues", "trace_directions", "load_paths", "run_config",
           "rt_options"]

RES = 0.5       # raster cell of the street map [m]


def rt_options(d=None):
    """The config's ``ray_tracing`` with defaults filled in.

    ``wall_thickness``: metres, for every material of the scene; None keeps the scene's own.
    Sionna's city scenes have 0.1 m slabs, whose front and back reflections cancel at some
    angles and frequencies. A thick (lossy) wall reflects at its front only.
    ``ue_polarization``: "V" (a row of vertical antennas) or "cross" (+-45 degree pairs)."""
    out = dict(wall_thickness=None, ue_polarization="V")
    unknown = set(d or {}) - set(out)
    if unknown:
        raise KeyError(f"unknown ray_tracing option(s): {sorted(unknown)}")
    out.update(d or {})
    if out["ue_polarization"] not in ("V", "cross"):
        raise ValueError("ue_polarization must be 'V' or 'cross'")
    if out["wall_thickness"] is not None:
        out["wall_thickness"] = float(out["wall_thickness"])
        if not out["wall_thickness"] > 0:
            raise ValueError("wall_thickness must be positive")
    return out


def _file(geo_path, kind):
    from rxlab._torch import paths
    return Path(paths.DATA_DIR) / "rt" / f"{Path(geo_path).stem}_{kind}.npz"


def street_from_open(open_ground):
    """Largest 4-connected component of a boolean raster."""
    from scipy import ndimage
    lab, _ = ndimage.label(open_ground)
    size = np.bincount(lab.ravel())
    size[0] = 0
    return lab == size.argmax() if size.any() else np.zeros_like(open_ground)


def street_map(sc):
    """dict of ``lo`` [2], and rasters ``open``, ``street`` and ``wall`` (metres to the
    nearest cell that is not open ground)."""
    from scipy import ndimage

    from rxlab.data.rt import _first, _outdoor
    b = sc.mi_scene.bbox()
    lo = np.array([_first(b.min.x), _first(b.min.y)])
    n = np.ceil((np.array([_first(b.max.x), _first(b.max.y)]) - lo) / RES).astype(int)
    x, y = (lo[i] + RES * (np.arange(n[i]) + 0.5) for i in (0, 1))
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    o = np.concatenate([_outdoor(sc, p) for p in np.array_split(xy, len(xy) // 2_000_000 + 1)])
    o = o.reshape(n)
    return dict(lo=lo, open=o, street=street_from_open(o),
                wall=ndimage.distance_transform_edt(o) * RES)


def sector_cells(m, site, cfg):
    """Centres [N, 2] and flat indices of the raster cells in the BS sector."""
    bs = np.asarray(site["bs_position"][:2])
    x, y = (m["lo"][i] + RES * (np.arange(m["open"].shape[i]) + 0.5) for i in (0, 1))
    X, Y = np.meshgrid(x, y, indexing="ij")
    r = np.hypot(X - bs[0], Y - bs[1])
    az = np.angle(np.exp(1j * (np.arctan2(Y - bs[1], X - bs[0]) - site["yaw"])))
    ok = ((r > cfg["min_distance"]) & (r < cfg["max_distance"])
          & (np.abs(az) < np.deg2rad(cfg["sector_deg"])))
    return np.stack([X[ok], Y[ok]], -1), np.flatnonzero(ok)


def place_ues(m, site, cfg, rng, num):
    """Up to ``num`` locations [N, 2], uniform over the allowed street cells, with
    ``min_spacing`` between any two (dart throwing). The order is random, so any
    leading part of it covers the whole sector too."""
    if cfg.get("region", "street") != "street":
        raise ValueError(f"ue_placement region {cfg['region']!r}: only 'street' exists")
    xy, idx = sector_cells(m, site, cfg)
    # + half a cell diagonal: the distance is between cell centres
    ok = m["street"].ravel()[idx] & (m["wall"].ravel()[idx] >= cfg["min_wall_distance"] + RES)
    xy, s = xy[ok], cfg["min_spacing"]
    out, cells = [], {}
    if len(xy) == 0:
        return np.zeros((0, 2))
    for p in xy[rng.integers(len(xy), size=30 * num)] + RES * (rng.random((30 * num, 2)) - 0.5):
        c = (int(p[0] // s), int(p[1] // s))
        if any(np.hypot(*(p - q)) < s for i in (-1, 0, 1) for j in (-1, 0, 1)
               for q in cells.get((c[0] + i, c[1] + j), ())):
            continue
        cells.setdefault(c, []).append(p)
        out.append(p)
        if len(out) == num:
            break
    return np.array(out)


def trace_directions(sc, site, xy, num_ue, array, num_tx_ant, height=1.5,
                     min_path_gain_db=-120.0, max_depth=4, max_paths=32, chunk=250,
                     samples=10_000_000, ue_polarization="V"):
    """Paths from the locations ``xy`` until ``num_ue`` covered ones are found: ``a``
    [N, 2, ntx, P], ``tau`` [N, P], ``k`` [N, P, 3] direction at the UE (Doppler), ``d``
    [N, P, 3] direction at the BS in the BS frame; plus ``xy`` [N, 2] and ``tried``.

    Covered: mean path gain (element pattern included) of at least ``min_path_gain_db``.
    Weaker links are mostly sampling artefacts: they change by many dB, or vanish, with
    the ray tracer's seed, and the channel would scale them up to unit power."""
    import sionna.rt as rt
    if ue_polarization == "cross" and num_tx_ant % 2:
        raise ValueError("cross-polarised UEs need an even number of antennas")
    bs, yaw = site["bs_position"], site["yaw"]
    sc.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern=array.pattern,
                                 polarization=array.polarization)
    sc.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=num_tx_ant // (2 if ue_polarization == "cross" else 1),
        pattern="iso", polarization=ue_polarization)
    for n in list(sc.transmitters) + list(sc.receivers):
        sc.remove(n)
    sc.add(rt.Transmitter("bs", position=bs, orientation=[yaw, 0., 0.]))
    ues = [rt.Receiver(f"ue{i}", position=[0., 0., height]) for i in range(chunk)]
    for u in ues:
        sc.add(u)
    solver, out, got, tried = rt.PathSolver(), [], 0, 0

    def unit(th, ph):
        return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    for i in range(0, len(xy), chunk):
        part = xy[i:i + chunk]
        n = len(part)                  # a short last chunk is padded: fixed shapes for Dr.Jit
        for u, p in zip(ues, np.concatenate([part, np.repeat(part[-1:], chunk - n, 0)])):
            u.position = [float(p[0]), float(p[1]), height]
        paths = solver(sc, max_depth=max_depth, los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=False, diffraction=True,
                       samples_per_src=samples, max_num_paths_per_src=4_000_000)
        a, tau = paths.cir(normalize_delays=True, out_type="numpy")   # [ue,ntx,1,2,P,1]
        a = a[:n, :, 0, :, :, 0].transpose(0, 2, 1, 3)
        valid = np.array(paths.valid)[:n, 0]
        a = a * valid[:, None, None]
        pw = (np.abs(a) ** 2).sum((1, 2))
        order = np.argsort(-pw, axis=1)[:, :max_paths]
        npad = ((0, 0), (0, max_paths - order.shape[1]))
        ok = pw.sum(1) / a[0, ..., 0].size >= 10 ** (min_path_gain_db / 10)

        def pick(v):
            v = np.take_along_axis(v, order.reshape(order.shape + (1,) * (v.ndim - 2)), 1)
            return np.pad(v, npad + ((0, 0),) * (v.ndim - 2))[ok]
        d = unit(np.array(paths.theta_t)[:n, 0], np.array(paths.phi_t)[:n, 0] - yaw)
        k = unit(np.array(paths.theta_r)[:n, 0], np.array(paths.phi_r)[:n, 0])
        gone = ~valid[..., None]
        out.append(dict(a=pick(a.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1),
                        tau=pick(np.where(valid, tau[:n, 0], 0.)),
                        k=pick(np.where(gone, 0., k)), d=pick(np.where(gone, 0., d)),
                        xy=part[ok]))
        got, tried = got + int(ok.sum()), tried + n
        if got >= num_ue:
            break
    r = {n: np.concatenate([o[n] for o in out])[:num_ue] for n in out[0]}
    r = {n: v.astype(np.complex64 if n == "a" else np.float32) for n, v in r.items()}
    return dict(r, tried=tried)


def single_antenna(a, name):
    """One linearly polarised antenna per UE from a traced +-45 degree pair: [N, 2, 2, P] ->
    [N, 2, 1, P]. Every location gets its own random rotation, the same in every run."""
    psi = np.random.default_rng([1, *name.encode()]).uniform(0, np.pi, len(a))
    w = np.stack([np.cos(psi), np.sin(psi)], -1).astype(np.float32)
    return np.einsum("nptl,nt->npl", a, w)[:, :, None]


def load_paths(geo_path, array, frequency, num_tx_ant, ray_tracing=None):
    fn = _file(geo_path, "paths")
    if not fn.exists():
        raise FileNotFoundError(f"{fn} not found; run `rxlab geo <config>.cfg`")
    with np.load(fn) as f:
        d = {n: f[n] for n in ("a", "tau", "k", "d")}
        meta = json.loads(str(f["meta"]))
    meta["ray_tracing"] = rt_options(meta.get("ray_tracing"))   # older files have none
    want = dict(pattern=array.pattern, polarization=array.polarization,
                ray_tracing=rt_options(ray_tracing))
    bad = {n: (meta[n], v) for n, v in want.items() if meta[n] != v}
    if num_tx_ant == 1 and d["a"].shape[2] == 2 and \
            meta["ray_tracing"]["ue_polarization"] == "cross":
        d["a"] = single_antenna(d["a"], Path(geo_path).stem)
    if bad or abs(meta["frequency"] / frequency - 1) > 1e-3 or d["a"].shape[2] != num_tx_ant:
        raise ValueError(f"{fn} was traced for {meta} and {d['a'].shape[2]} UE antennas, "
                         "which does not match the config")
    return d


def open_field(m, site, cfg, far=25.0):
    """Share of the sector's street area farther than ``far`` metres from any wall."""
    _, idx = sector_cells(m, site, cfg)
    s = m["street"].ravel()[idx]
    return float((m["wall"].ravel()[idx][s] > far).mean()) if s.any() else 1.0


def _new_site(sc, m, path, cfg, freq, rng):
    from rxlab.data.rt import make_site
    for _ in range(200):
        geo = make_site(sc, path.stem.rsplit("_", 1)[0], path.stem, rng, freq)
        _, idx = sector_cells(m, geo.site, cfg)
        area = m["street"].ravel()[idx].sum() * RES ** 2
        if area > 7500 and open_field(m, geo.site, cfg) < 0.4:
            save_geo_config(path, geo)
            print(f"{path.stem}: new site, {area:.0f} m2 of street")
            return
    raise RuntimeError(f"{path.stem}: no suitable site found")


def draw_map(ax, m, site, cfg, xy):
    """Streets white, courtyards light grey, buildings dark grey, UEs blue; BS at the
    bottom centre, boresight up."""
    bs, yaw, r = np.asarray(site["bs_position"][:2]), site["yaw"], cfg["max_distance"]
    c, s = np.cos(yaw), np.sin(yaw)
    n = 500
    g = np.linspace(-r, r, n)
    f = np.linspace(-15, r + 5, n // 2)
    L, F = np.meshgrid(g, f)                                  # left(-) .. right(+), forward
    X, Y = bs[0] + c * F + s * L, bs[1] + s * F - c * L
    i, j = (np.floor((v - m["lo"][k]) / RES).astype(int) for k, v in ((0, X), (1, Y)))
    inside = (i >= 0) & (j >= 0) & (i < m["open"].shape[0]) & (j < m["open"].shape[1])
    img = np.full(L.shape, 0.93)
    ii, jj = i[inside], j[inside]
    img[inside] = np.where(m["street"][ii, jj], 1.0, np.where(m["open"][ii, jj], 0.88, 0.62))
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower",
              extent=(-r, r, f[0], f[-1]), interpolation="nearest")
    d = np.asarray(xy) - bs
    ax.scatter(s * d[:, 0] - c * d[:, 1], c * d[:, 0] + s * d[:, 1], s=1.2, lw=0,
               color="#257de0")
    ax.plot(0, 0, marker="^", color="black", ms=7)
    ax.set_xticks([])
    ax.set_yticks([])


def map_sheet(items, cfg, fn, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    nc = min(4, len(items))
    nr = -(-len(items) // nc)
    fig, ax = plt.subplots(nr, nc, figsize=(4.6 * nc, 2.8 * nr + 0.9), squeeze=False,
                           layout="constrained")
    for a in ax.flat[len(items):]:
        a.set_axis_off()
    for a, (name, m, site, xy) in zip(ax.flat, items):
        draw_map(a, m, site, cfg, xy)
        a.set_title(f"{name}: {len(xy)} UEs", fontsize=10)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=5, color="#257de0", label="UE"),
        Line2D([], [], marker="^", ls="", color="black", label="base station"),
        Patch(fc="1.0", ec="0.6", label="street"),
        Patch(fc="0.88", ec="0.6", label="closed courtyard (no UEs)"),
        Patch(fc="0.62", label="building")], loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle(title, fontsize=12)
    fn.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fn, dpi=130)
    plt.close(fig)
    print(f"map -> {fn}")


def run_config(config, seed=0, map_only=False, sites=None, create_missing=False):
    from rxlab._torch import paths as P
    from rxlab._torch.bs_array import BSArray
    from rxlab._torch.parameters import Parameters
    from rxlab.data.rt import _load
    sp = Parameters(config)
    cfg, freq = sp.ue_placement, float(sp.carrier_frequency)
    opt = rt_options(getattr(sp, "ray_tracing", None))
    array = BSArray.from_config(sp.bs_array, None if getattr(sp, "fronthaul", None)
                                else sp.num_rx_antennas)
    files = [Path(P.CONFIG_DIR) / g for g in
             dict.fromkeys([*sp.geo_config, *getattr(sp, "geo_config_eval_sites", [])])]
    if sites:
        unknown = set(sites) - {f.stem for f in files}
        if unknown:
            raise SystemExit(f"sites not in {config}: {sorted(unknown)}")
        files = [f for f in files if f.stem in sites]
    missing = [f.stem for f in files if not f.exists()]
    if missing and not create_missing:
        raise SystemExit(f"no geo config for {missing}; --create-missing draws new sites")
    scene, items = None, []
    for f in files:
        geo = load_geo_config(f) if f.exists() else None
        name = geo.site["scene"] if geo else f.stem.rsplit("_", 1)[0]
        if geo and abs(geo.site["frequency"] / freq - 1) > 1e-3:
            raise SystemExit(f"{f} is for {geo.site['frequency'] / 1e9:g} GHz, the config uses "
                             f"{freq / 1e9:g} GHz")
        if name != scene:
            sc = _load(name, freq)
            if opt["wall_thickness"] is not None:
                for mat in sc.radio_materials.values():
                    mat.thickness = opt["wall_thickness"]
            m, scene = street_map(sc), name
        # own stream per site: a site does not depend on which others are run
        # own stream per site name: the same candidate UEs at every carrier frequency
        rng = np.random.default_rng([seed, *(geo.name if geo else f.stem).encode()])
        if not f.exists():
            _new_site(sc, m, f, cfg, freq, rng)
        site = load_geo_config(f).site
        cand = place_ues(m, site, cfg, rng, 3 * cfg["num_ue"])
        if map_only:
            xy = cand[:cfg["num_ue"]]
            print(f"{f.stem}: {len(cand)} candidate locations", flush=True)
        else:
            r = trace_directions(sc, site, cand, cfg["num_ue"], array,
                                 sp.num_antenna_ports, cfg["height"],
                                 cfg["min_path_gain_db"],
                                 ue_polarization=opt["ue_polarization"])
            xy, tried = r.pop("xy"), r.pop("tried")
            meta = dict(frequency=freq, pattern=array.pattern, polarization=array.polarization,
                        ue_placement=cfg, ray_tracing=opt, seed=seed)
            out = _file(f, "paths")
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, meta=json.dumps(meta), **r)
            np.savez(_file(f, "ue"), xy=xy)
            np_ = (np.abs(r["a"]).sum((1, 2)) > 0).sum(1).mean()
            short = "" if len(xy) == cfg["num_ue"] else "  ** fewer than num_ue **"
            print(f"{f.stem}: {len(xy)} UEs of {tried} tried, {np_:.1f} paths/UE -> "
                  f"{out}{short}", flush=True)
        items.append((f.stem, m, site, xy))
    what = "candidate UE locations (not traced)" if map_only else "traced UE locations"
    map_sheet(items, cfg, Path(P.DATA_DIR) / "rt" / "maps" /
              f"{sp.label}_{'candidates' if map_only else 'traced'}"
              f"{'_' + '_'.join(sites) if sites else ''}.png",
              f"{sp.label}: {what}; BS at the bottom, boresight up, "
              f"{cfg['max_distance']:.0f} m radius")
