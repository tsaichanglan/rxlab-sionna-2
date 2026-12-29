"""Ray-traced BS sites: geo config + matching propagation paths (``rxlab geo``).

    rxlab geo munich --num-sites 10 --num-ue 2000 --num-rx-ant 4

draws BS sites in a Sionna RT scene and writes, per site,

* ``assets/config/geo/<scene>_<i>.yaml``: the geo config, i.e. the buildings and
  obstacles within ``--radius`` as ``(x, y, height, sigma, eps)`` relative to
  the BS (see :mod:`rxlab.config.geo`), and the site parameters;
* ``assets/data/rt/<scene>_<i>_<A>ant.npz``: uplink paths of random outdoor UEs
  to that BS, read by :class:`rxlab._torch.rt_channel.RTChannel`.

``rxlab geo assets/config/geo/munich_00.yaml --grid 518`` instead writes the
geometry in front of an existing site's array to
``assets/data/geo/<name>_grid518.npz``: a dense height grid (:func:`scene_grid`)
and a cloud of the UE sector for the walls. Nothing is traced, and the geo config
is not changed.

Both come from the same scene, so the cloud describes the channel. UE positions
are used for tracing only; they are not stored in the geo config and never
reach the receiver.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rxlab.config.geo import GeoConfig, load_geo_config, save_geo_config

__all__ = ["paths_file", "grid_file", "load_grid", "scene_cloud", "scene_grid",
           "make_site", "trace_paths", "main"]


SECTOR_DEG = 60.0       # UEs are within +- this angle of the boresight


def paths_file(geo_path, num_rx_ant):
    from rxlab._torch import paths
    return Path(paths.DATA_DIR) / "rt" / f"{Path(geo_path).stem}_{num_rx_ant}ant.npz"


def grid_file(geo_path, n):
    from rxlab._torch import paths
    return Path(paths.DATA_DIR) / "geo" / f"{Path(geo_path).stem}_grid{n}.npz"


def load_grid(geo_path, n):
    """(cloud [N_pc, 5], height grid [n * n, 5]) in front of a geo config's BS."""
    fn = grid_file(geo_path, n)
    if not fn.exists():
        raise FileNotFoundError(f"{fn} not found; run `rxlab geo {geo_path} --grid {n}`")
    with np.load(fn) as d:
        if "cloud" not in d:
            raise ValueError(f"{fn} has an old format; run `rxlab geo {geo_path} --grid {n}`")
        return d["cloud"], d["grid"]


def _load(scene_name, frequency):
    import sionna.rt as rt
    if not hasattr(rt.scene, scene_name):
        raise ValueError(f"unknown Sionna RT scene {scene_name!r}")
    sc = rt.load_scene(getattr(rt.scene, scene_name))
    sc.frequency = frequency
    return sc


def _first(v):
    return float(np.asarray(v).ravel()[0])


def _is_ground(obj):
    b = obj.mi_mesh.bbox()
    return _first(b.max.z) - _first(b.min.z) < 0.5 and _first(b.min.z) < 0.5


def _outdoor(sc, xy, tol=0.1):
    """True where nothing stands on the ground plane z = 0 at ``xy`` [N, 2]."""
    import mitsuba as mi
    n = len(xy)
    o = mi.Point3f(xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32),
                   np.full(n, 1e3, np.float32))
    si = sc.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0, 0, -1)))
    return np.asarray(si.is_valid()) & (np.abs(np.asarray(si.p.z)) < tol)


def _to_bs_frame(p, bs, yaw):
    d = p - np.asarray(bs)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], -1)


def scene_cloud(sc, bs, yaw, num_points, radius, rng, sector_deg=180.0):
    """[num_points, 5] cloud, uniform over the building/obstacle surfaces within
    ``radius`` (horizontal) of the BS and ``sector_deg`` of its boresight (default:
    all around). The ground plane is left out."""
    import mitsuba as mi
    objs = [o for o in sc.objects.values() if not _is_ground(o)]
    area = np.array([_first(o.mi_mesh.surface_area()) for o in objs])
    n_try = 1_000_000
    out = []
    for _ in range(20):
        for o, n in zip(objs, rng.multinomial(n_try, area / area.sum())):
            if n == 0:
                continue
            u = rng.random((3, n)).astype(np.float32)
            ps = o.mi_mesh.sample_position(mi.Float(0.), mi.Point2f(u[0], u[1]))
            p = np.stack([np.asarray(ps.p.x), np.asarray(ps.p.y), np.asarray(ps.p.z)], -1)
            p = p[np.hypot(p[:, 0] - bs[0], p[:, 1] - bs[1]) < radius]
            p = _to_bs_frame(p, bs, yaw)
            p = p[np.abs(np.arctan2(p[:, 1], p[:, 0])) <= np.deg2rad(sector_deg)]
            m = o.radio_material
            mat = [_first(m.conductivity), _first(m.relative_permittivity)]
            out.append(np.concatenate([p, np.tile(mat, (len(p), 1))], 1))
        if sum(map(len, out)) >= num_points:
            break
    p = np.concatenate(out)
    if len(p) < num_points:
        raise RuntimeError(f"only {len(p)} surface points within {radius} m and "
                           f"{sector_deg} degrees of the BS boresight")
    return p[rng.permutation(len(p))[:num_points]].astype(np.float32)


def scene_grid(sc, site, n):
    """[n * n, 5] cloud: the topmost surface at every node of an n x n grid.

    The grid is a square in front of the array, in the BS frame: x (boresight)
    from 0 to 2 r, y from -r to r with r = ``site["radius"]``. It contains the
    sector in which :func:`trace_paths` puts the UEs; nothing behind the BS. Row
    ``i * n + j`` is x index i, y index j (cell centres). Unlike :func:`scene_cloud`
    it includes the ground, and only what is visible from above: no facades, nothing
    under a roof or bridge. Nodes outside the scene
    get the ground height and the material of the ground."""
    import mitsuba as mi
    bs, yaw, r = np.asarray(site["bs_position"]), site["yaw"], site["radius"]
    ax = (np.arange(n) + 0.5) / n * 2 * r
    x, y = (g.ravel() for g in np.meshgrid(ax, ax - r, indexing="ij"))
    c, s = np.cos(yaw), np.sin(yaw)
    o = mi.Point3f((bs[0] + c * x - s * y).astype(np.float32),
                   (bs[1] + s * x + c * y).astype(np.float32),
                   np.full(n * n, 1e3, np.float32))
    si = sc.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0, 0, -1)))
    hit = np.asarray(si.is_valid())
    z = np.where(hit, np.asarray(si.p.z), 0.0)
    mat = np.full((n * n, 2), np.nan)
    ground = None
    for obj in sc.objects.values():
        m = obj.radio_material
        v = [_first(m.conductivity), _first(m.relative_permittivity)]
        mat[hit & np.asarray(si.shape == mi.ShapePtr(obj.mi_mesh))] = v
        if _is_ground(obj):
            ground = v
    if ground is not None:
        mat[~hit] = ground
    if np.isnan(mat).any():
        raise RuntimeError("grid nodes without a radio material")
    return np.column_stack([x, y, z - bs[2], mat]).astype(np.float32)


def make_site(sc, scene_name, name, rng, frequency, num_points=4096, radius=200.0,
              min_buildings=0.05):
    """A random outdoor mast (10-25 m) with a random boresight."""
    b = sc.mi_scene.bbox()
    lo = np.array([_first(b.min.x), _first(b.min.y)])
    hi = np.array([_first(b.max.x), _first(b.max.y)])
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.7
    while True:
        xy = mid + half * rng.uniform(-1, 1, 2)
        ring = xy + 60 * np.sqrt(rng.random((400, 1))) * _unit(rng.uniform(0, 2 * np.pi, 400))
        built = 1 - _outdoor(sc, ring).mean()
        if _outdoor(sc, xy[None])[0] and built > min_buildings:
            break
    bs = [float(xy[0]), float(xy[1]), float(rng.uniform(10, 25))]
    yaw = float(rng.uniform(-np.pi, np.pi))
    site = dict(scene=scene_name, bs_position=[round(v, 3) for v in bs], yaw=round(yaw, 5),
                frequency=float(frequency), radius=float(radius))
    pts = scene_cloud(sc, site["bs_position"], site["yaw"], num_points, radius, rng)
    return GeoConfig(name, pts, site)


def _unit(a):
    return np.stack([np.cos(a), np.sin(a)], -1)


def trace_paths(sc, site, num_ue, num_rx_ant, num_tx_ant, rng, max_depth=4, max_paths=32,
                chunk=250, ue_height=1.5, sector_deg=SECTOR_DEG, diffraction=True):
    """Uplink paths of ``num_ue`` random outdoor UEs in the BS sector: dict of
    ``a`` [N, A, ntx, P] complex, ``tau`` [N, P] s, ``k`` [N, P, 3] unit
    direction from the UE towards each path. Traced BS -> UE (reciprocity)."""
    import sionna.rt as rt
    bs, yaw, radius = site["bs_position"], site["yaw"], site["radius"]
    dual = num_rx_ant > 1
    sc.tx_array = rt.PlanarArray(num_rows=1, num_cols=num_rx_ant // 2 if dual else 1,
                                 pattern="tr38901", polarization="cross" if dual else "V")
    sc.rx_array = rt.PlanarArray(num_rows=1, num_cols=num_tx_ant, pattern="iso",
                                 polarization="V")
    for n in list(sc.transmitters) + list(sc.receivers):
        sc.remove(n)
    sc.add(rt.Transmitter("bs", position=bs, orientation=[yaw, 0., 0.]))
    solver = rt.PathSolver()
    # a fixed set of receivers that only moves: Dr.Jit recompiles when their number changes
    ues = [rt.Receiver(f"ue{i}", position=[0., 0., ue_height]) for i in range(chunk)]
    for u in ues:
        sc.add(u)
    A, T, K, got, tried = [], [], [], 0, 0
    pool, draws = np.zeros((0, 2)), 0
    while got < num_ue:
        if tried >= 4 * chunk and got < 0.2 * tried:
            raise RuntimeError(f"only {got} of {tried} UEs are covered at this site")
        r = radius * np.sqrt(rng.uniform(0.01, 1, 4 * chunk))
        az = yaw + np.deg2rad(sector_deg) * rng.uniform(-1, 1, 4 * chunk)
        xy = np.asarray(bs[:2]) + r[:, None] * _unit(az)
        pool = np.concatenate([pool, xy[_outdoor(sc, xy)]])
        draws += 1
        if draws > 50 * (1 + num_ue // chunk):
            raise RuntimeError("no outdoor area in the sector")
        if len(pool) < chunk:
            continue
        xy, pool = pool[:chunk], pool[chunk:]
        for u, p in zip(ues, xy):
            u.position = [float(p[0]), float(p[1]), ue_height]
        tried += chunk
        paths = solver(sc, max_depth=max_depth, los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=False, diffraction=diffraction)
        a, tau = paths.cir(normalize_delays=True, out_type="numpy")   # [ue,ntx,1,A,P,1]
        a = a[:, :, 0, :, :, 0].transpose(0, 2, 1, 3)
        tau = tau[:, 0]
        th, ph = np.array(paths.theta_r)[:, 0], np.array(paths.phi_r)[:, 0]
        k = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        valid = np.array(paths.valid)[:, 0]
        pw = (np.abs(a) ** 2).sum((1, 2)) * valid
        order = np.argsort(-pw, axis=1)[:, :max_paths]
        npad = max_paths - order.shape[1]
        a = np.take_along_axis(a * valid[:, None, None], order[:, None, None], 3)
        tau = np.take_along_axis(np.where(valid, tau, 0.), order, 1)
        k = np.take_along_axis(k, order[..., None], 1)
        ok = pw.sum(1) > 0
        A.append(np.pad(a, ((0, 0),) * 3 + ((0, npad),))[ok])
        T.append(np.pad(tau, ((0, 0), (0, npad)))[ok])
        K.append(np.pad(k, ((0, 0), (0, npad), (0, 0)))[ok])
        got += int(ok.sum())
    return dict(a=np.concatenate(A)[:num_ue].astype(np.complex64),
                tau=np.concatenate(T)[:num_ue].astype(np.float32),
                k=np.concatenate(K)[:num_ue].astype(np.float32))


def main(argv=None):
    from rxlab._torch import paths as P
    a = argparse.ArgumentParser(prog="rxlab geo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("scene", help="Sionna RT scene with flat ground (munich, etoile, florence, "
                   "simple_street_canyon_with_cars), or an existing geo config (.yaml) with a "
                   "site: block, to trace its paths only, or a config (.cfg) with bs_array and "
                   "ue_placement, to place UEs on the streets of all its sites and trace them")
    a.add_argument("--num-sites", type=int, default=1)
    a.add_argument("--start", type=int, default=0, help="index of the first site (file name)")
    a.add_argument("--num-points", type=int, default=4096, help="N_pc")
    a.add_argument("--grid", type=int, metavar="N", help="with an existing geo config: write "
                   "its N x N height grid and sector cloud, and stop")
    a.add_argument("--num-ue", type=int, default=2000)
    a.add_argument("--num-rx-ant", type=int, default=4, help="BS antennas")
    a.add_argument("--num-tx-ant", type=int, default=2, help="UE antenna ports")
    a.add_argument("--frequency", type=float, default=2.14e9)
    a.add_argument("--radius", type=float, default=200.0)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--map-only", action="store_true", help="with a config (.cfg): draw the UE "
                   "locations of its sites, trace nothing")
    a.add_argument("--sites", nargs="*", help="with a config: only these site names")
    a.add_argument("--create-missing", action="store_true", help="with a config: draw a new "
                   "BS site for every listed geo config that does not exist")
    args = a.parse_args(argv)
    if args.grid is not None and (args.grid < 1 or not args.scene.endswith(".yaml")):
        a.error("--grid needs a positive size and an existing geo config (.yaml)")
    if args.scene.endswith(".cfg"):
        from rxlab.data.street import run_config
        return run_config(args.scene, args.seed, args.map_only, args.sites,
                          args.create_missing)
    rng = np.random.default_rng(args.seed)

    def trace(sc, geo, path):
        out = paths_file(path, args.num_rx_ant)
        out.parent.mkdir(parents=True, exist_ok=True)
        d = trace_paths(sc, geo.site, args.num_ue, args.num_rx_ant, args.num_tx_ant, rng)
        np.savez(out, **d)
        print(f"{path.name}: {len(geo.points)} points, {len(d['a'])} UEs, "
              f"{(np.abs(d['a']).sum((1, 2)) > 0).sum(1).mean():.1f} paths/UE -> {out}",
              flush=True)

    if args.scene.endswith(".yaml"):
        path = Path(args.scene)
        geo = load_geo_config(path)
        if not geo.site:
            raise SystemExit(f"{path} has no site: block, so its paths cannot be traced")
        sc = _load(geo.site["scene"], geo.site["frequency"])
        if args.grid:
            s = geo.site
            grid = scene_grid(sc, s, args.grid)
            cloud = scene_cloud(sc, s["bs_position"], s["yaw"], args.num_points,
                                s["radius"], rng, SECTOR_DEG)
            out = grid_file(path, args.grid)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, grid=grid, cloud=cloud)
            print(f"{path.name}: {len(grid)} grid + {len(cloud)} cloud points, "
                  f"{2 * geo.site['radius'] / args.grid:.2f} m spacing -> {out}")
            return None
        return trace(sc, geo, path)
    sc = _load(args.scene, args.frequency)
    done = i = 0
    while done < args.num_sites:
        name = f"{args.scene}_{args.start + done:02d}"
        path = Path(P.CONFIG_DIR) / "geo" / f"{name}.yaml"
        geo = make_site(sc, args.scene, name, rng, args.frequency, args.num_points, args.radius)
        try:
            trace(sc, geo, path)
        except RuntimeError as e:                 # blocked site: draw another
            i += 1
            print(f"{name}: {e}; redrawing")
            if i > 20 * args.num_sites:
                raise
            continue
        save_geo_config(path, geo)
        done += 1
