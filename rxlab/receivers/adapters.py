"""Receivers behind the RxInput -> RxOutput protocol.

Each adapter builds a receiver of :mod:`rxlab._torch` with the same
constructor arguments as the TF ``E2E_Model`` did and translates the call
(Sionna 2: positional arguments). The receiver is stored as
``self._receiver``, so attribute paths in
:class:`rxlab.config.presets.WeightLoad` (``"_receiver._est._cnn"``) read the
same as in the TF code.

Weights: :func:`load_receiver_weights` applies a recipe's weight loads. A
converted ``<stem>.pt`` state_dict is loaded with ``strict=True``; otherwise
the original TF file (h5 / pickled ``get_weights()`` list) is read by the
target module's ``load_tf_weights``, which must assign every parameter.
Either way a mismatch raises instead of being skipped (the TF h5 by-name load
skipped mismatching layers silently).
"""

from __future__ import annotations

from pathlib import Path

import torch

from rxlab.config.presets import LegacyEvalRecipe, ReceiverSpec
from rxlab.receivers.base import Receiver, RxInput, RxOutput

__all__ = ["BaselineAdapter", "NRXAdapter", "MDXAdapter", "HybridAdapter",
           "build_receiver", "load_receiver_weights", "WeightLoadError", "LEGACY_NAMES"]


class WeightLoadError(RuntimeError):
    pass


class _Adapter(Receiver):
    def __init__(self, receiver, spec: ReceiverSpec, mcs_arr_eval_idx: int, result_name: str):
        super().__init__()
        self._receiver = receiver
        self.spec = spec
        self._mcs_arr_eval = [mcs_arr_eval_idx]
        self.result_name = result_name

    @property
    def inner(self):
        return self._receiver


class BaselineAdapter(_Adapter):
    """``BaselineReceiver``: the ``baseline_<estimator>_<detector>`` family."""

    def __init__(self, receiver, spec, mcs_arr_eval_idx, result_name, return_tb_status=False):
        super().__init__(receiver, spec, mcs_arr_eval_idx, result_name)
        est = (spec.estimator or {}).get("type")
        self._perfect = est == "perfect"
        self._genie_da = est == "genie_da"
        self._return_tb_status = return_tb_status
        self.needs = frozenset({"h_true"} if self._perfect else
                               {"x_true"} if self._genie_da else set())

    def call(self, inp: RxInput, training=False):
        if self._genie_da:
            # the TF E2E_Model writes the true grid into the estimator
            est = self._receiver.est
            xs = est._remove_nulled_scs(inp.genie["x_true"])
            est.x_true = xs.squeeze(2) if xs.shape[2] == 1 else xs[:, :, 0]
        if self._perfect:
            out = self._receiver(inp.y, inp.genie["h_true"], inp.no)
        else:
            out = self._receiver(inp.y, inp.no)
        b_hat, tb_crc = out if self._return_tb_status else (out, None)
        return RxOutput(b_hat=b_hat, tb_crc=tb_crc)


class _HLsMixin:
    """``use_h_ls=True``: take the initial channel estimate from the source
    (``Batch.h_ls``, Data Lake captures) instead of the receiver's own LS."""

    def _init_h_ls(self, use_h_ls):
        self._use_h_ls = bool(use_h_ls)
        if self._use_h_ls:
            self.needs = frozenset(self.needs | {"h_ls"})

    def _h_ls_kw(self, inp):
        return {"h_ls": inp.genie["h_ls"]} if self._use_h_ls else {}


class NRXAdapter(_HLsMixin, _Adapter):
    """``NeuralPUSCHReceiver`` (inference path)."""

    def __init__(self, receiver, spec, mcs_arr_eval_idx, result_name, use_h_ls=False):
        super().__init__(receiver, spec, mcs_arr_eval_idx, result_name)
        self._init_h_ls(use_h_ls)

    def call(self, inp: RxInput, training=False):
        if training:
            raise NotImplementedError("use rxlab.train for training")
        b_hat, h_hat_refined, h_hat, tb_crc = self._receiver(
            (inp.y, inp.active_dmrs), self._mcs_arr_eval,
            mcs_ue_mask_eval=inp.mcs_ue_mask, **self._h_ls_kw(inp))
        return RxOutput(b_hat=b_hat, tb_crc=tb_crc, h_hat=h_hat_refined, h_hat_init=h_hat)


class HybridAdapter(NRXAdapter):
    """``HybridPUSCHReceiver``: NRX trunk; path A neural LLRs, path B LMMSE."""

    def call(self, inp: RxInput, training=False):
        self._receiver.current_no = inp.no   # noise-variance head reads N0 out of band
        return super().call(inp, training)


class MDXAdapter(_HLsMixin, _Adapter):
    """``MDNeuralPUSCHReceiver`` (inference path). The TF call also took the
    true channel and grid; they fed only a debug tensor, so the torch receiver
    ignores them and the adapter declares no genie needs."""

    needs = frozenset()

    def __init__(self, receiver, spec, mcs_arr_eval_idx, result_name, use_h_ls=False):
        super().__init__(receiver, spec, mcs_arr_eval_idx, result_name)
        self._init_h_ls(use_h_ls)

    def call(self, inp: RxInput, training=False):
        if training:
            raise NotImplementedError("use rxlab.train for training")
        b_hat, h_hat_refined, h_hat, tb_crc = self._receiver(
            (inp.y, inp.active_dmrs, inp.no, inp.mcs_ue_mask, None, None, inp.y.shape[0]),
            mcs_arr_eval=self._mcs_arr_eval, mcs_ue_mask_eval=inp.mcs_ue_mask,
            **self._h_ls_kw(inp))
        return RxOutput(b_hat=b_hat, tb_crc=tb_crc, h_hat=h_hat_refined, h_hat_init=h_hat)


# Display names the TF E2E_Model used as result keys (comparison with old
# pickles only; never a key in new results).
LEGACY_NAMES = {
    "mdx": "Model Driven Receiver", "nrx": "Neural Receiver",
    "baseline_perf_csi_kbest": "Baseline - Perf. CSI & K-Best",
    "baseline_perf_csi_lmmse": "Baseline - Perf. CSI & LMMSE",
    "baseline_lmmse_kbest": "Baseline - LMMSE+K-Best",
    "baseline_lmmse_lmmse": "Baseline - LMMSE+LMMSE",
    "baseline_lsnn_lmmse": "Baseline - LS/nn+LMMSE",
    "baseline_lslin_lmmse": "Baseline - LS/lin+LMMSE",
    "baseline_lslin_kbest": "Baseline - LS/lin+K-Best",
    "baseline_multistage_lmmse": "Baseline - MultiStage+LMMSE",
}


def build_receiver(sys_parameters, spec: ReceiverSpec, mcs_arr_eval_idx=0,
                   return_tb_status=False, use_h_ls=False):
    """Build the adapter for ``spec``. ``sys_parameters`` must have been
    created with ``system=spec.legacy_system``."""
    from rxlab import _torch  # noqa: F401  (paths)
    if use_h_ls and spec.type not in ("mdx", "nrx"):
        raise ValueError(f"use_h_ls needs MDX or NRX, not {spec.legacy_system!r}")
    if sys_parameters.system != spec.legacy_system:
        raise ValueError(f"sys_parameters.system={sys_parameters.system!r} but the "
                         f"spec is for {spec.legacy_system!r}")
    if not spec.runs_on("rxlab"):
        raise ValueError(f"{spec.legacy_system!r} is not supported by rxlab")
    name = LEGACY_NAMES.get(spec.legacy_system, spec.legacy_system)
    if spec.type == "modular":
        from rxlab._torch.baseline_rx import BaselineReceiver
        rx = BaselineReceiver(sys_parameters, return_tb_status=return_tb_status,
                              mcs_arr_eval_idx=mcs_arr_eval_idx)
        return BaselineAdapter(rx, spec, mcs_arr_eval_idx, name,
                               return_tb_status=return_tb_status)
    if spec.type == "nrx" and spec.detector is None:
        from rxlab._torch.neural_rx import NeuralPUSCHReceiver
        return NRXAdapter(NeuralPUSCHReceiver(sys_parameters, False), spec,
                          mcs_arr_eval_idx, name, use_h_ls=use_h_ls)
    if spec.type == "hybrid":
        from rxlab._torch.hybrid_rx import HybridPUSCHReceiver
        sys_parameters.hybrid_path = spec.options["hybrid_path"]
        return HybridAdapter(HybridPUSCHReceiver(sys_parameters, False), spec,
                             mcs_arr_eval_idx, name)
    if spec.type == "mdx" and not spec.options.get("ablation"):
        from rxlab._torch.md_rx import MDNeuralPUSCHReceiver
        return MDXAdapter(MDNeuralPUSCHReceiver(sys_parameters, False), spec,
                          mcs_arr_eval_idx, name, use_h_ls=use_h_ls)
    if spec.type == "mdx" and spec.options.get("ablation"):
        from rxlab._torch.ablation_rx import AblationReceiver
        rx = AblationReceiver(sys_parameters, False)
        # the combination is chosen in the config, so it goes into the name
        return MDXAdapter(rx, spec, mcs_arr_eval_idx, rx.combo_name, use_h_ls=use_h_ls)
    raise NotImplementedError(f"no receiver for {spec.legacy_system!r} (type {spec.type})")


# ---------------------------------------------------------------------------
# weights

def _resolve(target, adapter):
    obj = adapter
    for part in target.split(".") if target else []:
        obj = getattr(obj, part)
    return obj


def _transfer_path(sys_parameters, weights_dir: Path, attr="transfer_weights_path"):
    """A weights path from the config (``transfer_weights_path`` or another
    ``@<attr>``): TF configs write it relative to the old ``scripts/`` folder
    (``../weights/<file>``); look the file up in ``weights_dir``. None if the
    config does not set it."""
    v = getattr(sys_parameters, attr, None)
    if not v:
        return None
    p = Path(v)
    return p if p.is_absolute() and p.exists() else weights_dir / p.name


def _candidates(path: Path):
    """Converted state_dict first, then the original TF file."""
    stem = path.name[:-3] if path.name.endswith(".h5") else path.name
    return [path.with_name(stem + ".pt"), path]


def load_receiver_weights(adapter, recipe: LegacyEvalRecipe, sys_parameters,
                          mcs_arr_eval_idx=0, verbose=True):
    """Apply the recipe's weight loads. Returns a report list of
    ``(target, path, kind, n_tensors)``."""
    from rxlab._torch import paths
    weights_dir = Path(paths.WEIGHTS_DIR)
    report = []
    fmt = dict(label=sys_parameters.label, mcs=mcs_arr_eval_idx,
               front_end=getattr(sys_parameters, "ablation_front_end", ""))
    for wl in recipe.weights:
        # "" = the whole receiver; otherwise a path below the adapter
        module = adapter.inner if wl.target == "" else _resolve(wl.target, adapter)
        if module is None:          # e.g. no learned front end
            continue
        paths_ = []
        for cand in wl.candidates:
            if cand.startswith("@"):
                p = _transfer_path(sys_parameters, weights_dir, cand[1:])
                paths_ += _candidates(p) if p is not None else []
            else:
                paths_ += _candidates(weights_dir / cand.format(**fmt))
        found = next((p for p in paths_ if p.exists()), None)
        target = wl.target or "receiver"
        if found is None:
            if wl.required:
                raise WeightLoadError(f"no weights for {target}; tried: "
                                      + ", ".join(str(p) for p in paths_))
            continue
        if found.suffix == ".pt":
            state = torch.load(found, map_location="cpu", weights_only=True)
            module.load_state_dict(state, strict=True)
            kind, n = "state_dict", len(state)
        else:
            if not hasattr(module, "load_tf_weights"):
                raise WeightLoadError(f"{type(module).__name__} cannot read TF weights "
                                      f"({found}); convert them first")
            n = module.load_tf_weights(str(found))
            kind = "tf"
        report.append((target, str(found), kind, n))
        if verbose:
            print(f"[rxlab] weights {found.name} -> {target}: {n} tensors ({kind})")
    return report
