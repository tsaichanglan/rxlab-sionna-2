"""Experiment spec: ``experiments/<study>/experiment.yaml`` (design 3.3, 3.8).

Receivers come from presets (old ``system`` strings) built on ``rxlab._torch``
(Sionna 2.2 / PyTorch). ``repo`` must be ``rxlab`` (the default); the legacy
TF repos are not part of this package.

```yaml
name: eval_4x2_tdla
repo: rxlab                        # default (the only value)
eval: {channel_type_eval: NTDLlow, tdl_models: [A], n_size_bwp_eval: 273, ...}
mcs_index: [9, 14, 19]             # mcs column, indexed by mcs_arr_eval_idx
receivers:                         # entry name = receiver_key unless key: is given
  baseline_lslin_lmmse: {preset: baseline_lslin_lmmse, config: baselines_4x2.cfg}
  mdx:                  {preset: mdx, config: mdx_res_blocks2_var_mcs_it1_ext.cfg}
  nrx_mcs9:             {key: nrx, preset: nrx, config: nrx_4qam.cfg, mcs_index: [9]}
sweep:
  num_tx: [2]
  mcs_arr_eval_idx: [0, 1, 2]
  snr_db: {start: -12, stop: 15, step: 1}          # or a list
  stop: {max_mc_iter: 2000, num_target_block_errors: 500, target_bler: 1e-4}
seed: 42
imports:                           # legacy result pickles, for overlays
  - {file: ../../legacy/mdx_alan/eval_4x2_tdla/baselines_4x2_tdla_results,
     names: {"Baseline - LS/lin+LMMSE": baseline_lslin_lmmse}, keep: [...]}
figures:
  - {name: bler_4x2_tdla, metric: bler, facet: mcs_arr_eval_idx, ...}
```

``preset`` defaults to the entry name. Per receiver, ``sweep`` (with
``stop``), ``eval``, ``mcs_index`` and ``batch_size`` may be overridden
(``receivers.mdx.sweep.snr_db.stop=8``). Dotted CLI overrides apply to the
whole tree. Unknown keys are an error, so a typo cannot silently fall back to a
default.

Framework-neutral: must not import torch or sionna.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

__all__ = ["Experiment", "ReceiverRun", "load_experiment", "snr_grid", "channel_name",
           "ExperimentError"]

_TOP = {"name", "repo", "eval", "mcs_index", "receivers", "sweep", "seed",
        "imports", "figures", "description", "n_prb", "channel"}
_RECEIVER = {"preset", "config", "eval", "sweep", "note", "batch_size", "key", "mcs_index"}
_SWEEP = {"num_tx", "mcs_arr_eval_idx", "snr_db", "stop"}
_STOP = {"max_mc_iter", "num_target_block_errors", "num_target_bit_errors",
         "target_bler", "target_ber", "early_stop"}
_IMPORT = {"file", "names", "keep", "num_tx", "mcs_arr_eval_idx", "mcs_index"}
_FIGURE = {"name", "metric", "x", "facet", "row", "receivers", "sources", "num_tx",
           "mcs_arr_eval_idx", "mcs", "xlim", "ylim", "title", "ncols", "figsize"}


class ExperimentError(ValueError):
    pass


def _check(d, allowed, where):
    unknown = set(d) - allowed
    if unknown:
        raise ExperimentError(f"{where}: unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}")


def snr_grid(spec) -> list[float]:
    if isinstance(spec, (list, tuple)):
        return [float(s) for s in spec]
    _check(spec, {"start", "stop", "step"}, "snr_db")
    start, stop, step = float(spec["start"]), float(spec["stop"]), float(spec.get("step", 1))
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    return [round(start + i * step, 6) for i in range(n)]


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass
class ReceiverRun:
    """One receiver entry with its sweep resolved. ``key`` names the entry
    (and the task); ``receiver_key`` is what rows are stored under (default:
    the entry name). Several entries may share a receiver_key, e.g. one model
    per MCS."""
    key: str
    preset: str
    config: str
    eval: dict
    num_tx: list
    mcs_arr_eval_idx: list
    snr_db: list
    stop: dict
    batch_size: int | None = None
    receiver_key: str = ""
    mcs_index: list | None = None

    def mcs_of(self, mcs_arr_eval_idx):
        return None if self.mcs_index is None else int(self.mcs_index[mcs_arr_eval_idx])

    def config_hash(self, repo: str, config_digest: str = "") -> str:
        """Identity of the simulated setup, without the sweep axes and stop
        rule (those are row keys / do not change the estimate).

        Includes ``backend="torch"``: the Sionna 2 port draws different random
        numbers than the TF code, so it agrees with TF rows statistically (z-test,
        tests/golden) but not count for count. Its rows therefore never resume
        onto, or pool with, TF rows of the same setup; both stay comparable in
        the store. Which code ran is in ``git_sha``."""
        from rxlab.config.presets import config_repo
        blob = json.dumps(dict(repo=config_repo(repo), preset=self.preset, config=self.config,
                               config_digest=config_digest, eval=self.eval, backend="torch"),
                          sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


@dataclass
class Experiment:
    path: Path
    name: str
    repo: str
    eval: dict
    mcs_index: list | None
    receivers: dict
    sweep: dict
    seed: int | None
    imports: list = field(default_factory=list)
    figures: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def dir(self) -> Path:
        return self.path.parent

    @property
    def results_dir(self) -> Path:
        return self.dir / "results"

    def import_path(self, imp) -> Path:
        """Path of an ``imports:`` entry. The stored TF results live under
        ``legacy/`` in the TF repo, which this repo does not contain: a missing
        ``.../legacy/...`` path is looked up there (``RXLAB_TF_REPO``, default
        ``../rxlab`` next to this repo)."""
        path = (self.dir / imp["file"]).resolve()
        if not path.exists() and "legacy" in path.parts:
            tf_repo = Path(os.environ.get("RXLAB_TF_REPO",
                                          Path(__file__).resolve().parents[3] / "rxlab"))
            alt = tf_repo.joinpath(*path.parts[path.parts.index("legacy"):])
            if alt.exists():
                return alt
        return path

    @property
    def figs_dir(self) -> Path:
        return self.dir / "figs"

    def receiver_runs(self, only=None) -> list[ReceiverRun]:
        runs = []
        for key, r in self.receivers.items():
            if only and key not in only:
                continue
            sweep = _merge(self.sweep, r.get("sweep"))
            runs.append(ReceiverRun(
                key=key, preset=r.get("preset", key), config=r["config"],
                eval=_merge(self.eval, r.get("eval")),
                num_tx=list(sweep["num_tx"]), mcs_arr_eval_idx=list(sweep["mcs_arr_eval_idx"]),
                snr_db=snr_grid(sweep["snr_db"]), stop=dict(sweep["stop"]),
                batch_size=r.get("batch_size"), receiver_key=r.get("key", key),
                mcs_index=r.get("mcs_index", self.mcs_index)))
        if only:
            missing = set(only) - {r.key for r in runs}
            if missing:
                raise ExperimentError(f"no such receivers: {sorted(missing)}")
        return runs

    def mcs_of(self, mcs_arr_eval_idx):
        return None if self.mcs_index is None else int(self.mcs_index[mcs_arr_eval_idx])


def load_experiment(path, overrides=()) -> Experiment:
    path = Path(path)
    if path.is_dir():
        path = path / "experiment.yaml"
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    d = OmegaConf.to_container(cfg, resolve=True)
    if "legacy_repo" in d:
        raise ExperimentError(f"{path}: 'legacy_repo' is now 'repo' (default: rxlab, "
                              f"the canonical code)")
    _check(d, _TOP, str(path))
    for k in ("name", "receivers", "sweep"):
        if k not in d:
            raise ExperimentError(f"{path}: missing '{k}'")
    _check(d["sweep"], _SWEEP, "sweep")
    _check(d["sweep"].get("stop", {}), _STOP, "sweep.stop")
    for key, r in d["receivers"].items():
        _check(r, _RECEIVER, f"receivers.{key}")
        if "config" not in r:
            raise ExperimentError(f"receivers.{key}: missing 'config'")
        _check(r.get("sweep", {}), _SWEEP, f"receivers.{key}.sweep")
        _check(r.get("sweep", {}).get("stop", {}), _STOP, f"receivers.{key}.sweep.stop")
    for i, imp in enumerate(d.get("imports") or []):
        _check(imp, _IMPORT, f"imports[{i}]")
    for i, fig in enumerate(d.get("figures") or []):
        _check(fig, _FIGURE, f"figures[{i}]")
    if d.get("repo", "rxlab") != "rxlab":
        raise ExperimentError(f"{path}: repo {d['repo']!r}: only 'rxlab' (the legacy TF "
                              "repos are not part of the Sionna 2 port)")
    return Experiment(path=path.resolve(), name=d["name"], repo=d.get("repo", "rxlab"),
                      eval=d.get("eval") or {}, mcs_index=d.get("mcs_index"),
                      receivers=d["receivers"], sweep=d["sweep"], seed=d.get("seed"),
                      imports=d.get("imports") or [], figures=d.get("figures") or [], raw=d)


def channel_name(ev: dict):
    """Channel column from eval overrides, e.g. ``NTDLlow-A@56mps``."""
    ct = ev.get("channel_type_eval")
    if ct is None:
        return None
    models = ev.get("tdl_models") or ev.get("cdl_models")
    v = ev.get("max_ut_velocity_eval")
    s = str(ct)
    if models:
        s += "-" + "".join(str(m) for m in models)
    if v is not None:
        s += f"@{float(v):g}mps"
    return s
