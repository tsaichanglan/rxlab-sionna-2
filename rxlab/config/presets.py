"""Old ``system`` strings as presets (design 3.1, 3.5).

``preset("baseline_cnn_nofft_kbest")`` returns a :class:`ReceiverSpec`
(``type=modular, estimator={type: cnn, do_fft: False}, detector=kbest``), so
old scripts and result labels keep resolving. Each preset also carries the
:class:`LegacyEvalRecipe` that ``legacy/mdx_alan/scripts/evaluate.py`` uses for
that system (XLA flag, graph mode, batch size, warm-up call, weight files), so
the phase 1 adapters can reproduce the legacy runs exactly.

Recipes marked ``verified=True`` reproduce a golden (tests/golden). The others
are transcribed from ``evaluate.py`` and not yet checked against a run.

Sionna 2.2 port: ``xla_compat`` and ``graph_mode`` are TF settings, kept in
the recipes for provenance and ignored (evaluation is eager unless
``compile_mode`` asks for ``torch.compile``); ``warmup`` and ``weights`` are
used as before.

Framework-neutral: must not import torch or Sionna.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

__all__ = ["ReceiverSpec", "LegacyEvalRecipe", "WeightLoad", "PRESETS",
           "preset", "preset_names", "legacy_recipe", "runs_on", "CANONICAL_FROM",
           "config_repo"]

# The canonical code (repo "rxlab", package rxlab._torch, a port of the TF
# rxlab._tf, itself a copy of mdx_alan's utils) accepts mdx_alan's system
# strings and uses mdx_alan's recipes.
CANONICAL_FROM = "mdx_alan"


def config_repo(repo: str) -> str:
    """The repo whose configs, weights and recipes ``repo`` uses."""
    return CANONICAL_FROM if repo == "rxlab" else repo


@dataclass(frozen=True)
class ReceiverSpec:
    """Structured description of a receiver (design 3.5)."""
    type: str                                  # modular | mdx | nrx | hybrid | graph | duidd
    estimator: dict | None = None              # modular / duidd: {"type": ..., **options}
    detector: str | None = None                # modular / hybrid / graph: lmmse | kbest | ...
    options: dict = field(default_factory=dict)
    legacy_system: str = ""                    # the old string; the adapters build from it
    repos: tuple = ("mdx_alan",)               # legacy repos that accept the string

    def to_dict(self) -> dict:
        return asdict(self)

    def runs_on(self, repo: str) -> bool:
        return config_repo(repo) in self.repos

    def spec_hash(self) -> str:
        """Hash of what defines the receiver (not of where it can run)."""
        d = self.to_dict()
        d.pop("repos")
        blob = json.dumps(d, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


@dataclass(frozen=True)
class WeightLoad:
    """Load weights into ``target`` (attribute path below the E2E model, ``""``
    for the whole receiver) from the first existing candidate file. Templates
    use ``{label}`` (config label) and ``{mcs}`` (MCS array index)."""
    target: str
    candidates: tuple
    required: bool = True
    # Templates may also use {front_end} (``ablation_front_end``); a candidate
    # "@<attr>" is the path in the config attribute <attr> (skipped if unset).
    # A target that resolves to None is skipped.


@dataclass(frozen=True)
class LegacyEvalRecipe:
    xla_compat: bool              # TF sionna.config.xla_compat (ignored on torch)
    graph_mode: str               # TF sim_ber graph_mode "xla" | "graph" (ignored on torch)
    batch: str = "eval"           # "eval" -> batch_size_eval, "small" -> batch_size_eval_small
    warmup: bool = False          # call e2e(1, 1.) after building (creates variables)
    weights: tuple = ()           # WeightLoad entries, applied after the warm-up
    set_num_it: bool = False      # receiver._neural_rx.num_it = num_nrx_iter_eval
    needs_cov: bool = False       # covariance matrices (compute_cov_mat.py) must exist
    verified: bool = False


# ---------------------------------------------------------------------------
# estimator / detector vocabulary of the baseline_<est>_<det> strings
_EST = {
    "perf_csi": {"type": "perfect"},
    "lslin": {"type": "ls", "interpolation": "lin"},
    "lsnn": {"type": "ls", "interpolation": "nn"},
    "lmmse": {"type": "lmmse"},
    "multistage": {"type": "multistage"},
    "dct": {"type": "dct"},
    "ara": {"type": "ara"},
    "cnn": {"type": "cnn", "do_fft": True},
    "cnn_nofft": {"type": "cnn", "do_fft": False},
    "combcnn": {"type": "combcnn"},
    "tfm": {"type": "tfm"},
    "geowm": {"type": "geowm"},
    "genie_da": {"type": "genie_da"},
    "chnna": {"type": "chnna"},
    "chea": {"type": "chea", "size": "base"},
    "cheaxl": {"type": "chea", "size": "xl"},
}
_DET = ("lmmse", "kbest", "oampnet", "oampep", "mmnet")

_ALL_REPOS = ("mdx_alan", "deep_echo", "sst_mdx", "sst_nrx", "sst_duidd")

# Which repos accept which string (from each repo's E2E_Model.__init__).
_REPOS = {
    "baseline_lmmse_kbest": _ALL_REPOS,
    "baseline_lmmse_lmmse": _ALL_REPOS,
    "baseline_lslin_lmmse": _ALL_REPOS,
    "baseline_lsnn_lmmse": _ALL_REPOS,
    "baseline_perf_csi_kbest": _ALL_REPOS,
    "baseline_perf_csi_lmmse": _ALL_REPOS,
    "baseline_lslin_kbest": ("mdx_alan", "deep_echo", "sst_mdx"),
    "baseline_multistage_lmmse": ("mdx_alan", "deep_echo"),
    "nrx": _ALL_REPOS,
    "mdx": ("mdx_alan", "deep_echo", "sst_mdx"),
}


def _w(target, *candidates, required=True):
    return WeightLoad(target, tuple(candidates), required)


def _baseline_recipe(est, det):
    """Recipe for baseline_<est>_<det>, as evaluate.py runs it."""
    wiener = est in ("lmmse", "multistage", "dct")
    if det == "lmmse" and est in ("lslin", "lsnn", "multistage", "combcnn", "tfm",
                                  "genie_da", "chnna", "chea", "cheaxl", "dct"):
        weights = {
            "combcnn": (_w("_receiver._est._cnn", "{label}_combcnn_weights"),),
            "tfm": (_w("_receiver._est._tfm", "{label}_tfm_weights"),),
            "chnna": (_w("_receiver._est._chnn", "{label}_chnna_weights"),),
            "chea": (_w("_receiver._est._chea", "{label}_chea_weights"),),
            "cheaxl": (_w("_receiver._est._chea", "{label}_cheaxl_weights"),),
        }.get(est, ())
        return LegacyEvalRecipe(True, "xla", "eval", warmup=bool(weights),
                                weights=weights, needs_cov=wiener,
                                verified=est in ("lslin", "multistage"))
    if est == "lslin" and det == "kbest":
        return LegacyEvalRecipe(True, "xla", "eval")
    if est in ("lmmse", "perf_csi") and det == "kbest":
        return LegacyEvalRecipe(False, "graph", "small", needs_cov=est == "lmmse")
    if est == "lmmse" and det == "lmmse":
        return LegacyEvalRecipe(False, "graph", "small", needs_cov=True,
                                verified=True)
    if est == "perf_csi" and det == "lmmse":
        return LegacyEvalRecipe(False, "graph", "eval")
    if est == "ara" and det == "lmmse":
        return LegacyEvalRecipe(False, "graph", "eval", warmup=True, weights=(
            _w("_receiver._est._ara", "{label}_ara_mcs{mcs}_weights",
               "{label}_ara_weights"),))
    if est in ("cnn", "cnn_nofft") and det == "lmmse":
        return LegacyEvalRecipe(False, "graph", "eval", warmup=True, weights=(
            _w("_receiver._est._cnn", f"{{label}}_{est}_weights"),))
    if est == "geowm":
        return LegacyEvalRecipe(True, "graph", "eval", weights=(
            _w("_receiver._est._net", "{label}_geowm_weights"),))
    if det == "oampnet":
        pre = {"lslin": "", "multistage": "ms_", "perf_csi": "perfcsi_",
               "ara": "ara_", "cnn": "cnn_"}.get(est, f"{est}_")
        est_w = {"ara": (_w("_receiver._est._ara", "{label}_ara_mcs{mcs}_weights",
                            "{label}_ara_weights"),),
                 "cnn": (_w("_receiver._est._cnn", "{label}_cnn_mcs{mcs}_weights",
                            "{label}_cnn_weights"),)}.get(est, ())
        return LegacyEvalRecipe(est == "multistage", "graph", "eval", warmup=True,
                                weights=est_w + (_w(
                                    "_receiver._detector.detector",
                                    f"{{label}}_{pre}oampnet_mcs{{mcs}}_weights",
                                    f"{{label}}_{pre}oampnet_weights",
                                    "{label}_oampnet_mcs{mcs}_weights"),),
                                needs_cov=est == "multistage")
    if det == "oampep":
        return LegacyEvalRecipe(False, "graph", "eval", needs_cov=True, weights=(_w(
            "_receiver._detector.detector", "{label}_ms_oampep_mcs{mcs}_weights"),))
    if det == "mmnet":
        return LegacyEvalRecipe(False, "graph", "eval", warmup=True, weights=(
            _w("_receiver._detector.detector", "{label}_mmnet_mcs{mcs}_weights",
               "{label}_mmnet_weights"),))
    # combinations evaluate.py has no block for (e.g. multistage_kbest)
    return LegacyEvalRecipe(wiener, "graph", "small" if det == "kbest" else "eval",
                            needs_cov=wiener)


def _build() -> dict[str, tuple[ReceiverSpec, LegacyEvalRecipe | None]]:
    p: dict[str, tuple[ReceiverSpec, LegacyEvalRecipe | None]] = {}
    mdx_alan_baselines = [
        "baseline_ara_kbest", "baseline_ara_lmmse", "baseline_ara_oampnet",
        "baseline_chea_kbest", "baseline_chea_lmmse", "baseline_cheaxl_kbest",
        "baseline_cheaxl_lmmse", "baseline_chnna_lmmse", "baseline_cnn_kbest",
        "baseline_cnn_lmmse", "baseline_cnn_nofft_kbest", "baseline_cnn_nofft_lmmse",
        "baseline_cnn_oampnet", "baseline_combcnn_kbest", "baseline_combcnn_lmmse",
        "baseline_dct_kbest", "baseline_dct_lmmse", "baseline_genie_da_lmmse",
        "baseline_geowm_kbest", "baseline_geowm_lmmse",
        "baseline_lmmse_kbest", "baseline_lmmse_lmmse", "baseline_lslin_kbest",
        "baseline_lslin_lmmse", "baseline_lslin_mmnet", "baseline_lslin_oampnet",
        "baseline_lsnn_lmmse", "baseline_multistage_kbest",
        "baseline_multistage_lmmse", "baseline_multistage_oampep",
        "baseline_multistage_oampnet",
        "baseline_perf_csi_kbest", "baseline_perf_csi_lmmse",
        "baseline_perf_csi_oampnet", "baseline_tfm_kbest", "baseline_tfm_lmmse",
    ]
    for name in mdx_alan_baselines:
        body = name[len("baseline_"):]
        det = next(d for d in _DET if body.endswith("_" + d))
        est = body[: -len(det) - 1]
        spec = ReceiverSpec("modular", estimator=dict(_EST[est]), detector=det,
                            legacy_system=name, repos=_REPOS.get(name, ("mdx_alan",)))
        p[name] = (spec, _baseline_recipe(est, det))

    p["mdx"] = (ReceiverSpec("mdx", legacy_system="mdx", repos=_REPOS["mdx"]),
                LegacyEvalRecipe(True, "xla", "eval", warmup=True, weights=(
                    _w("", "{label}_weights.h5", "@transfer_weights_path"),),
                    set_num_it=True, verified=True))
    p["nrx"] = (ReceiverSpec("nrx", legacy_system="nrx", repos=_REPOS["nrx"]),
                LegacyEvalRecipe(True, "xla", "eval", warmup=True, weights=(
                    _w("", "{label}_weights"),), set_num_it=True, verified=True))
    for path, gm, det in (("a", "xla", "neural"), ("b", "graph", "lmmse")):
        p[f"hybrid_{path}"] = (
            ReceiverSpec("hybrid", detector=det, options={"hybrid_path": path},
                         legacy_system="hybrid"),
            LegacyEvalRecipe(True, gm, "eval", warmup=True,
                             weights=(_w("", "{label}_weights"),), set_num_it=True))
    # stage-wise MDX ablation (ablation_rx.py): ablation_combo and
    # ablation_front_end come from the config (or eval overrides). The front-end
    # load is skipped for the lsnn front end (front_end_net is None); the MDX
    # checkpoint is loaded after it, as the TF evaluate.py did.
    p["mdx_ablation"] = (
        ReceiverSpec("mdx", options={"ablation": True}, legacy_system="mdx_ablation"),
        LegacyEvalRecipe(True, "xla", "eval", warmup=True, weights=(
            _w("_receiver.front_end_net", "@ara_front_end_weights",
               "{label}_{front_end}_weights"),
            _w("", "{label}_weights.h5", "{label}_weights", "@transfer_weights_path")),
            set_num_it=True))

    # deep-echo
    p["deep_echo"] = (ReceiverSpec("graph", legacy_system="deep_echo",
                                   repos=("deep_echo",)), None)
    p["deep_echo_kbest"] = (ReceiverSpec("graph", detector="kbest",
                                         legacy_system="deep_echo_kbest",
                                         repos=("deep_echo",)), None)
    p["nrx_kbest"] = (ReceiverSpec("nrx", detector="kbest", legacy_system="nrx_kbest",
                                   repos=("deep_echo",)), None)
    # SST DUIDD
    for chest in ("lslin", "lsnn", "lmmse", "perf_csi"):
        p[f"{chest}_duidd"] = (ReceiverSpec("duidd", estimator=dict(_EST[chest]),
                                            legacy_system=f"{chest}_duidd",
                                            repos=("sst_duidd",)), None)
    return p


PRESETS = _build()

# Recipes that differ by repo: (repo, system) -> recipe. Anything not listed
# uses the mdx_alan recipe in PRESETS.
_REPO_RECIPES = {
    # deep-echo evaluate_metrics.py: same XLA flag / batch as mdx_alan for these
    ("deep_echo", "baseline_lslin_lmmse"): LegacyEvalRecipe(True, "xla", "eval",
                                                            verified=True),
    # MDX: deep-echo does not set num_it after loading
    ("deep_echo", "mdx"): LegacyEvalRecipe(True, "xla", "eval", warmup=True, weights=(
        _w("", "{label}_weights.h5", "@transfer_weights_path"),), verified=True),
    ("deep_echo", "nrx"): LegacyEvalRecipe(True, "xla", "eval", warmup=True, weights=(
        _w("", "{label}_weights", "@transfer_weights_path"),)),
    ("deep_echo", "deep_echo"): LegacyEvalRecipe(True, "xla", "eval", warmup=True, weights=(
        _w("", "{label}_weights.h5", "@transfer_weights_path"),)),
}


def preset(name: str) -> ReceiverSpec:
    """The ReceiverSpec for an old ``system`` string."""
    try:
        return PRESETS[name][0]
    except KeyError:
        raise KeyError(f"unknown system string {name!r}; known: "
                       f"{', '.join(sorted(PRESETS))}") from None


def legacy_recipe(name: str, repo: str = "mdx_alan") -> LegacyEvalRecipe:
    """How ``repo``'s evaluation script runs ``name``; error if not transcribed.
    ``repo="rxlab"`` (canonical code) uses the mdx_alan recipes."""
    repo = config_repo(repo)
    if (repo, name) in _REPO_RECIPES:
        rec = _REPO_RECIPES[(repo, name)]
    elif repo == "mdx_alan" and name in PRESETS:
        rec = PRESETS[name][1]
    else:
        rec = None
    if rec is None:
        raise KeyError(f"no legacy eval recipe for {name!r} in {repo}")
    return rec


def runs_on(name: str, repo: str) -> bool:
    return preset(name).runs_on(repo)


def preset_names() -> list[str]:
    return sorted(PRESETS)
