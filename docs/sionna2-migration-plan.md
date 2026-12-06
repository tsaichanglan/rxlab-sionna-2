# rxlab on Sionna 2.2.0: migration plan, API conversion, workflow changes

Source: `~/aerial-work/rxlab` (TF 2.15 + patched Sionna 0.19.2, phases 0–3 of
`docs/unified-framework-design.md` done). Target: this repo, `rxlab-sionna-2`,
on **Sionna 2.2.0 (PyTorch)**. Reference style: `sionna-v2.2.0/tutorials/phy`
(`5G_NR_PUSCH.ipynb`, `Neural_Receiver.ipynb`).

This is step 5b–5f of the design doc's Part 5, done as one port of the
`rxlab/` package.

## 1. Scope

| In scope | Out of scope |
|---|---|
| Everything under `rxlab/rxlab/`, including the canonical receiver code `rxlab/_tf/` | `legacy/` (all three source repos), their scripts and their Sionna fork submodule |
| `tests/` (unit tests and golden comparison; the golden CSVs are kept as frozen reference data) | Re-recording goldens on TF (TF is not installed here) |
| `experiments/` (YAML specs, stored Parquet results, figures) | deep-echo graph receivers and SST code, which never moved out of `legacy/` |
| Data the canonical code reads from `legacy/mdx_alan`: `config/*.cfg`, `weights/*`. It is copied to `assets/` as data, not as code. | |

**Environment found on this machine:** Python 3.12, Sionna 2.2.0, torch 2.13
(NV build), numpy 2.1, pandas 3.0, h5py, omegaconf, pyarrow, matplotlib,
scipy. **No TensorFlow, and no usable GPU** (`/dev/nvidia0` exists but NVML
fails to initialise, so `torch.cuda.is_available()` is False). All checks
below therefore run on CPU (20 cores, 119 GB RAM). The Monte Carlo budgets in
the checks are reduced to fit.

## 2. Plan

### 2.1 Principles

1. **Port file by file first, refactor later.** `rxlab/_tf/<name>.py` becomes
   `rxlab/_torch/<name>.py` with the same classes, arguments and op order, so
   each file can be diffed against its TF original during review. The
   estimator/detector registry split (design 3.5) comes after the port is
   verified, not during it.
2. **Framework-neutral code is copied unchanged**: `config/`, `results/`,
   `plot/`, `eval/experiment.py`, `cli.py` (except the eval wiring). The rule
   that this code must not import TensorFlow was written so it would survive
   this port.
3. **TF is gone, not frozen.** The design doc's "both backends in one repo"
   (5.3) is dropped, because TF is not installed and `legacy/` is out of scope.
   The TF reference results are the stored counts: `tests/golden/*.csv` and
   `experiments/*/results/*.parquet`.
4. **Weights are converted, not retrained**, where weight files exist
   (MDX, NRX, ARA, CNN, OAMP-Net, MMNet). One converter per layer type, each
   tested on a single layer (design 5.4).
5. **Keep the NVIDIA headers** on every NRX-derived file (`_nrx/`, and
   `_torch/` files ported from `neural_rx.py`, `e2e_model.py`, `parameters.py`,
   `utils.py` and `baseline_rx.py`).

### 2.2 Target layout

```
rxlab/
  __init__.py            # no TF_USE_LEGACY_KERAS; sets nothing global
  config/  results/  plot/   # copied unchanged
  data/base.py           # Batch (NamedTuple of torch.Tensor), DataSource protocol
  data/sim.py            # SimSource (torch) -> rxlab/_nrx/sim_source.py
  receivers/base.py      # RxInput / RxOutput, Receiver(torch.nn.Module)
  receivers/adapters.py  # was legacy_adapters.py: thin wrappers, same contract
  e2e.py                 # E2EModel(torch.nn.Module)
  build.py               # was legacy/runner.py: Parameters -> source + receiver + weights
  eval/                  # experiment.py unchanged; sim_metrics.py, evaluator.py on torch
  weights/convert.py     # TF h5 / pickled get_weights() -> state_dict (.pt)
  _nrx/                  # NRX-derived glue (sim_source, masking, eval_params)
  _torch/                # 1:1 port of rxlab/_tf
    parameters.py tdl.py channel_models.py models/*.json
    baseline_rx.py multistage_estimator.py noise_est.py err_var.py genie_da_estimator.py
    ara_estimator.py cnn_estimator.py comb_cnn_estimator.py chea_estimator.py
    dct_estimator.py transformer_estimator.py chnna_estimator.py
    oampnet_detector.py mmnet_detector.py
    neural_rx.py md_rx.py hybrid_rx.py ablation_rx.py
    keras_layers.py paths.py   # (TF e2e_model.py / utils.py / model_weights.py -> train/)
  train/                 # rxlab train: model.py loop.py weights.py run.py
assets/config/*.cfg      # from legacy/mdx_alan/config
assets/weights/*         # originals (LFS) + converted *.pt
```

`rxlab/legacy/` (repo activation, `cd` into `scripts/`, one repo per process)
is removed. Only one implementation is left, so there is nothing to activate.

### 2.3 Steps and exit checks

| Step | Work | Exit check |
|---|---|---|
| 0. Skeleton | `pyproject.toml` (sionna==2.2.0, torch, numpy>=2), copy the neutral code, `assets/`, unit tests for config/results/presets | Neutral unit tests pass unchanged |
| 1. Foundations | `parameters.py`, `tdl.py`, `channel_models.py` (NTDL, ScaledCDL, MultiUserCDL, DoubleTDL; UMi/UMa via Sionna), `SimSource`, `E2EModel`, `simulate`, `build`, `Evaluator` | Channel statistics on the golden setup (NTDLlow TDL-A, 4x2, 273 PRB): per-tap power, RMS delay spread and Doppler match the TDL-A profile. Shapes and dtypes of `y`, `h`, `x` match the TF code. |
| 2. Classical receivers | `baseline_rx.py` (LS nn/lin, LMMSE, MultiStage, perfect CSI, genie DA, K-best, LMMSE detection, noise and error-variance estimators) | BLER for `baseline_lslin_lmmse` and `baseline_multistage_lmmse` within MC error of `tests/golden/goldens.csv` (z-test, `results/compare.py`). These have no weights, so any difference is a port bug. |
| 3. Weight converter | `weights/convert.py`: Dense, Conv2D (incl. grouped / depthwise / separable), LayerNorm, BatchNorm, bare `tf.Variable`s. h5 read with `h5py`, pickles with `pickle` (lists of numpy arrays). | Per-layer test: random input through a reference numpy implementation of the TF layer equals the torch layer to ~1e-6. Every target parameter is loaded (`strict=True`) and none is left at its initial value without an explicit allow-list. |
| 4. Learned estimators / detectors | ARA, CNN, CombCNN, CHEA, DCT, TFM, CHNNA, OAMP-Net2, MMNet | Forward shapes match; converted weights load strictly; NMSE vs SNR is plausible against stored figures where they exist |
| 5. MDX and NRX | `neural_rx.py`, `md_rx.py`, `hybrid_rx.py`, `ablation_rx.py` | `mdx` and `nrx` BLER goldens within MC error; parameter counts equal the TF counts (MDX: 115 variables in the h5) |
| 6. Training | `utils.training_loop` -> `rxlab/train/` (Adam, the receivers' own losses, checkpoints as `state_dict`) | One short training run decreases the loss; save → load round-trips |
| 7. Studies | `rxlab eval experiments/eval_4x2_tdla` on torch | New rows overlay the stored TF rows (`rxlab compare`) |

Steps 2 and 5 are where correctness is decided. The golden budget (6000 blocks
per point, 273 PRB) is large for CPU, so the checks first run with a reduced
budget and report z-scores with that sample size.

### 2.4 Known gaps and risks

- **No covariance matrices in `weights/`** (`*_time/freq/space_cov_mat.npy`).
  `baseline_lmmse_lmmse` and MDX's LMMSE front end need them. Regenerate them
  with Sionna 2.2's `tdl_freq_cov_mat` / `tdl_time_cov_mat`, or estimate them
  empirically from `SimSource` (what the legacy `compute_cov_mat.py` did), and
  record provenance next to the file.
- **RNG.** Bit-exact agreement with TF goldens is impossible. Agreement is a
  z-test within MC error. Seeded torch runs are reproducible among themselves.
- **CPU only.** Throughput sets the Monte Carlo budgets. Measure peak memory at
  273 PRB on the largest setup before the MDX/NRX checks (design 5.5).
- **Sionna default changes** (see 3.4), especially TDL. Port the custom
  `tdl.py`, not upstream, so the golden channel is unchanged.
- **Keras layer semantics** that need care in the converter: `padding="same"`
  for even kernels, separable convs, LayerNorm axes, BatchNorm epsilon
  (Keras 1e-3, torch 1e-5), and channels-last vs channels-first flatten order.

### 2.5 Status (2026-12-06)

Every receiver module of `rxlab/_tf` is ported to `rxlab/_torch` and builds
through `rxlab.build.build`. Training is ported to `rxlab/train` (`rxlab
train`, see "Training" below). The tests run without TensorFlow (`pytest
tests`: 50 pass on CPU).

Goldens (z-test against `tests/golden/goldens.csv`, 1200 blocks per point vs
6000 in TF):

| System | 1 dB | 2 dB | 3 dB |
|---|---|---|---|
| `baseline_lslin_lmmse` | z = 0.57 | −1.85 | 1.07 |
| `mdx` (115 tensors) | 0.607 vs 0.583 | 0.265 vs 0.261 | 0.058 vs 0.065 |
| `nrx` (121 tensors) | z = +2.55 | +0.01 | −2.10 |
| `baseline_lmmse_lmmse` | z = −1.16 | +0.98 | −0.81 |
| `baseline_multistage_lmmse` (2 / 3 / 4 dB) | z = +2.03 | −1.88 | −0.18 |

All points are within |z| <= 3 (`tests/golden/compare.py --only-matched`).

Checks for the modules without goldens:

| Module | Check |
|---|---|
| CNN, ARA, OAMP-Net2, MMNet | TF weights load strictly. `cdl_16x8_mu` at 4 dB matches the stored TF BER/BLER; MMNet-iid fails (BLER 1) in TF too. |
| DCT, genie DA | Run on `baselines_4x2` (genie DA: BLER 0, the upper bound) |
| Transformer | Untrained output equals LS+lin exactly (zero-initialised read-out) |
| Comb-CNN, CHNN-A | Untrained output is near LS+lin, as in TF. Comb-CNN's err_var is the per-pilot mean, which includes each user's zero-pilot REs, as in TF. |
| CHEA / CHEA-XL | 36 290 / 273 794 parameters (TF: ~36 K / ~274 K). Only the layers TF calls are created, so the h5 order is kept. Untrained, the output is garbage, as documented. |
| Hybrid A / B | Both paths run (no weights available) |
| MDX ablation | `combo=mdx` gives the same result as `mdx`; `3` gives exactly `base` (MDX-BDemapper == Demapper); `base` lands on `baseline_lsnn_lmmse` |

No weight files exist for CHNN-A, transformer, comb-CNN, CHEA, hybrid or the
ARA+MDX checkpoint, so their converted weight order is checked against Keras
semantics only, not against a file.

Harness additions made while porting:

- `mdx_ablation` now has a recipe and an adapter (the TF repo listed it as
  unported). `ablation_combo` / `ablation_front_end` are eval overrides; the
  result name is the combination name.
- Weight candidates `@<attr>` (any config path attribute, e.g.
  `@ara_front_end_weights`) and `{front_end}`; a weight target that resolves to
  None is skipped.
- UMi / UMa: Sionna 2.2 keeps the topology in fixed-shape buffers, so
  `SimSource` calls `reset_topology()` when the batch size changes (warm-up
  batch of 1, then the real batch). TF accepted any shape. This affects
  evaluation as well as training.
- `imports:` in `experiment.yaml` still name `../../legacy/...`. A missing
  `legacy/` path is looked up in the TF repo (`RXLAB_TF_REPO`, default
  `../rxlab`), where the stored TF results are (`Experiment.import_path`).

- **Weight files are not in git yet.** `assets/weights/` (30 TF weight files,
  39 MB, copied from `legacy/mdx_alan/weights`) is left untracked, because
  `.gitattributes` stores it in Git LFS and git-lfs was not installed when the
  port was committed. To add them: install git-lfs (`sudo apt install git-lfs`,
  then `git lfs install`), `git add assets/weights` and commit; they become LFS
  objects. Until then, copy them from the TF repo
  (`legacy/mdx_alan/weights`) into `assets/weights/`. The LFS rule covers
  `assets/weights/**` only, not the source package `rxlab/weights/`.

#### Training (`rxlab train <config> <system>`)

`rxlab/train` replaces the TF `train_neural_rx.py`, the training branches of
`e2e_model.py`, `utils.training_loop` and `model_weights.py`. Trainable
systems: `nrx`, `mdx`, `mdx_ablation` (combination `mdx` only, with any front
end; ARA is loaded from `ara_front_end_weights` and frozen) and `hybrid`.
The order of steps is the TF one: warm-up call, transfer or resume,
`copy_stage0_to_new_stages`, then the loop (per-stage schedule, `cgnn_steps`,
MCS sampling and SNR offsets, eval losses per MCS, `MDX_GRAD_CLIP`,
`MDX_SNAPSHOT_EVERY`, NaN guard that reloads the last save).

Decisions and differences:

- **BatchNorm stays in inference mode.** The TF loop never put BN in training
  mode (the MDX h5 has moving mean 0 and variance 1), so the torch loop keeps
  the modules in `eval()` while it computes gradients.
- **Adam with epsilon 1e-7** (the Keras default), one optimizer over all
  stages, as in TF.
- **`lr_mul`** is applied as a gradient multiplier for transferred tensors,
  as in TF. Under Adam a constant gradient scale nearly cancels, so this does
  little in either implementation.
- **Weights are `state_dict` files**, `<out_dir>/<label>_weights.pt`
  (default `assets/weights`). Evaluation loads them directly, so a trained
  `.pt` needs no conversion. Resume loads the `.pt`, else the TF file of the
  same label.
- **Partial transfer** (TF: by Keras variable name) is by torch key and shape
  from a `.pt`. A TF file is transferred only when it fits exactly
  (positional); otherwise convert it with its own config first
  (`rxlab weights convert`) and transfer the `.pt`.
- **Seed** is `--seed` (random and logged by default; TF ignored `-seed`).
- **Logs**: `log.csv` and `config.txt` under `--logdir` (default
  `<repo>/logs/train`), plus TensorBoard if it is installed.
- **Not ported**: `train_tx=True` (trainable constellation; Sionna 2.2's
  `Constellation` has no trainable flag) raises `NotImplementedError`.

Checks (CPU):

| Check | Result |
|---|---|
| Smoke runs | `nrx` (~1 s/iter at batch 4), `hybrid` (~0.1-0.3 s/iter), `mdx` with strict transfer of the TF h5 (low loss from the start) |
| Save → eval round trip | Trained `.pt` loaded by the eval recipe: outputs identical (max diff 0.0) for `nrx`, `hybrid` (path B) and `mdx`; MDX BER 0 |
| Partial transfer, 1 → 2 iterations | 211 of 317 tensors transferred; `chnn.0` equal, `chnn.1` not; `copy_stage0_to_new_stages` makes `chnn.1` equal to `chnn.0`; `lr_mul` multipliers {0.001, 1.0} |
| Learning | `hybrid_16x8_mu`, batch 16, from scratch: data BCE starts at ln 2 = 0.693 (small-output init, as in TF) and falls steadily: 0.680 at 1000 iterations, 0.653 at 2000, 0.627 at 3000 (0.3 s/iter); still falling, so a full run is needed for useful weights |

## 3. API conversion

### 3.1 Imports (Sionna 0.19 → 2.2)

All modules move under `sionna.phy`. Every symbol rxlab uses exists in 2.2
except the ones marked **removed**.

| 0.19.x | 2.2.0 |
|---|---|
| `import sionna as sn`; `sn.config` | `import sionna.phy`; `sionna.phy.config` |
| `from sionna import PI, SPEED_OF_LIGHT` | `from sionna.phy import PI, SPEED_OF_LIGHT` (`sionna.phy.constants`) |
| `sionna.utils.{expand_to_rank, insert_dims, split_dim, flatten_dims, flatten_last_dims, ebnodb2no}` | `sionna.phy.utils.…` (same names) |
| `sionna.utils.BinarySource` | `sionna.phy.mapping.BinarySource` |
| `sionna.utils.log10` | **removed** → `torch.log10` |
| `sionna.utils.matrix_sqrt` | **removed** → `torch.linalg.cholesky` / eigendecomposition (as the TDL code needs) |
| `sionna.utils.matrix_inv` | **removed** → `torch.linalg.inv` (or `sionna.phy.utils.inv_cholesky`) |
| `sionna.utils.sim_ber` | `sionna.phy.utils.sim_ber` (rxlab keeps its own `simulate`, see 3.3) |
| `sionna.mapping.{Constellation, Demapper, SymbolDemapper, SymbolLogits2LLRs}` | `sionna.phy.mapping.…` |
| `sionna.mimo.{StreamManagement, lmmse_equalizer}`, `sionna.mimo.utils.whiten_channel` | `sionna.phy.mimo.…` |
| `sionna.ofdm.{ResourceGridDemapper, RemoveNulledSubcarriers, PilotPattern, LinearInterpolator, LinearDetector, KBestDetector, OFDMDetector, LSChannelEstimator}` | `sionna.phy.ofdm.…` |
| `sionna.ofdm.channel_estimation.BaseChannelInterpolator` | `sionna.phy.ofdm.BaseChannelInterpolator` (now an `Object`, not a layer) |
| `sionna.ofdm.LMMSEInterpolator` | **removed** → `sionna.phy.ofdm.LMMSEChannelEstimator(resource_grid, cov_mat_time, cov_mat_freq, cov_mat_space=None, order="t-f")`, or `sionna.phy.nr.PUSCHLMMSEChannelEstimator`. It is now a full estimator, not an interpolator passed into `LSChannelEstimator(interpolator=…)`. `baseline_rx.py` (two call sites) and `LowComplexityLMSEEstimator` change accordingly. |
| `sionna.nr.{PUSCHConfig, PUSCHDMRSConfig, TBConfig, CarrierConfig, PUSCHTransmitter, PUSCHReceiver, PUSCHPilotPattern, PUSCHLSChannelEstimator, TBDecoder, LayerDemapper}` | `sionna.phy.nr.…` |
| `sionna.channel.{OFDMChannel, AWGN, GenerateOFDMChannel, ApplyOFDMChannel, ChannelModel, gen_single_sector_topology}` | `sionna.phy.channel.…` |
| `sionna.channel.utils.{subcarrier_frequencies, cir_to_ofdm_channel, exp_corr_mat}` | `sionna.phy.channel.…` (`sionna.phy.channel.utils`) |
| `sionna.channel.tr38901.{PanelArray, UMi, UMa, TDL, CDL}` | `sionna.phy.channel.tr38901.…` |
| `sn.fec.utils.int_mod_2` etc. | `sionna.phy.fec.utils.…` |
| `sn.config.xla_compat = True` | **removed**: no XLA. Use `torch.compile`. |

### 3.2 Block and layer conventions

| TF / Sionna 0.19 | Sionna 2.2 / PyTorch |
|---|---|
| `class X(tf.keras.layers.Layer)` with `build(input_shape)` / `call(inputs)` | Sionna-style blocks: `class X(sionna.phy.Block)` with `build(*shapes)` / `call(...)`. `Block.__call__` casts inputs to the block's precision, builds lazily, then `forward` delegates to `call`. Plain NN parts: `torch.nn.Module` with `forward`, as in `Neural_Receiver.ipynb`. |
| `tf.keras.Model` (`E2E_Model`, weight holder) | `sionna.phy.Block` / `torch.nn.Module` |
| **List inputs**: `channel([x, no])`, `est([y, no])`, `det([y, h, err_var, no])`, `demapper([y, no])` | **Positional arguments**: `channel(x, no)`, `est(y, no)`, `det(y, h, err_var, no)`, `demapper(y, no)` |
| `dtype=tf.complex64` constructor argument | `precision="single"` (`"double"` for complex128) and `device=…`; defaults come from `sionna.phy.config.precision/device` |
| Keras `Dense(units)` / `Conv2D(filters, k, padding="same")` / `SeparableConv2D` / `LayerNormalization(axis=…)` / `BatchNormalization` | `nn.Linear(in, out)` / `nn.Conv2d(in, out, k, padding="same")` / depthwise `nn.Conv2d(groups=in)` + pointwise `1x1` / `nn.LayerNorm(normalized_shape)` / `nn.BatchNorm2d` (check eps). Input sizes must be given explicitly, or use `nn.Lazy*`. |
| Activations channels-last `[B, H, W, C]` | Convs run channels-first `[B, C, H, W]`. Permute at module boundaries and keep the TF flatten order where a reshape follows. |
| `tf.Variable(…, trainable=True)` | `nn.Parameter`. Non-trainable state → `register_buffer`. |
| `tf.function`, `jit_compile=True` | `torch.compile(mode="default")`, compiled once per shape (n_prb, num_tx) |
| `tf.GradientTape`, Keras optimizers | autograd, `torch.optim.Adam`; `torch.no_grad()` / `torch.inference_mode()` for evaluation |
| `model.save_weights(h5)`, `load_weights(by_name=True, skip_mismatch=True)`, pickled `get_weights()` lists | `torch.save(module.state_dict())` / `load_state_dict(strict=True)`. Silent mismatch skipping goes away. |

### 3.3 Tensor ops (TF → torch) used throughout `_tf/`

| TF | torch |
|---|---|
| `tf.shape(x)[0]`, `x.shape[0]` | `x.shape[0]` (always static in eager mode) |
| `tf.cast(x, tf.complex64)` | `x.to(torch.complex64)` (or `torch.complex(re, im)`) |
| `tf.complex(re, im)`, `tf.math.real/imag`, `tf.math.conj` | `torch.complex`, `.real/.imag`, `.conj()` (call `.resolve_conj()` before in-place ops) |
| `tf.transpose(x, perm)` | `x.permute(*perm)` |
| `tf.reshape`, `tf.expand_dims`, `tf.squeeze`, `tf.tile`, `tf.broadcast_to` | `reshape`, `unsqueeze`, `squeeze(dim)`, `repeat`, `expand` / `broadcast_to` |
| `tf.gather(x, idx, axis=a)` | `torch.index_select(x, a, idx)` or advanced indexing |
| `tf.gather_nd`, `tf.scatter_nd`, `tf.tensor_scatter_nd_update` | advanced indexing / `index_put` / `scatter` |
| `tf.boolean_mask(x, m)` | `x[m]` (data-dependent shape: keep outside compiled regions) |
| `tf.where(c, a, b)` | `torch.where(c, a, b)` |
| `tf.reduce_sum/mean/max(x, axis, keepdims)` | `x.sum/mean/amax(dim, keepdim)` |
| `tf.linalg.matmul(a, b, adjoint_b=True)` | `a @ b.mH` |
| `tf.linalg.inv / cholesky / solve / eigh / diag / diag_part` | `torch.linalg.inv / cholesky / solve / eigh`, `torch.diag_embed`, `torch.diagonal(..., dim1=-2, dim2=-1)` |
| `tf.signal.fft / ifft / fftshift` | `torch.fft.fft / ifft / fftshift` (give `dim`) |
| `tf.nn.relu/gelu/sigmoid/softmax` | `torch.relu`, `F.gelu` (TF default exact; torch default exact), `torch.sigmoid`, `torch.softmax` |
| `tf.map_fn(tf.random.shuffle, x)` | `torch.argsort(torch.rand(...), dim=1)` then `gather` |
| `tf.random.uniform / normal`, `tf.random.set_seed` | `sionna.phy.utils.{uniform, normal, randint}` (they use `sionna.phy.config.torch_rng()`), seeded with `sionna.phy.config.seed = s` |
| `tf.one_hot(i, depth)` | `F.one_hot(i, depth)` |
| `tf.stop_gradient(x)` | `x.detach()` |
| `tf.keras.backend.clear_session()` | `del model; gc.collect(); torch.cuda.empty_cache()` (GPU only) |
| `tf.config.experimental.enable_tensor_float_32_execution(False)` | `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False` |

### 3.4 Sionna behaviour changes that affect results

- **TDL defaults**: 2.2 `TDL(los_angle_of_arrival=arccos(0.7), spec_version="19.2")`;
  0.19 used `PI/4` and has no `delay_spread` argument on `__call__`. The
  custom `_tf/tdl.py` (which adds a per-call `delay_spread`) is ported as is,
  and `NTDLChannel` keeps using it.
- **LMMSE channel estimation**: see `LMMSEInterpolator` above. The low-complexity
  per-PRB LMMSE variant in `baseline_rx.py` is rebuilt on `LMMSEChannelEstimator`.
- **`ChannelModel.__call__(batch_size, num_time_steps, sampling_frequency)`**:
  unchanged signature, but returns torch tensors `(a, tau)`.
- **`gen_single_sector_topology`**: same name. Optional arguments now default
  to scenario values (`None`), and it takes `precision`/`device`.
- **`sim_ber`** has `compile_mode` instead of `graph_mode` and returns
  `(ber, bler)` tensors only, no counts. rxlab's own `simulate` keeps
  per-point counts for the ResultStore, so it stays.
- **Private attributes** that rxlab reads on `PUSCHTransmitter`
  (`_tb_size`, `_num_bits_per_symbol`, `_target_coderate`, `_resource_grid`)
  still exist in 2.2. Prefer the public `resource_grid` / `pilot_pattern`
  properties where they exist.

## 4. Workflow changes

| Area | Before (TF) | After (Sionna 2.2) |
|---|---|---|
| Install | `git submodule update --init`; `pip install -e legacy/deep_echo/ext/sionna`; `pip install -e .[dev]`; TF 2.15; `TF_USE_LEGACY_KERAS` on aarch64 | `pip install -e .[dev]` with `sionna==2.2.0` and torch. No submodule, no TF, no Keras switch. |
| Device | `-gpu N` flags, `CUDA_VISIBLE_DEVICES` | `sionna.phy.config.device` (`"cpu"` / `"cuda:0"`), CLI `--device` |
| Graph mode | recipe `graph_mode: graph \| xla`, `sn.config.xla_compat` | Eager by default. `compile_mode` (`default`, `reduce-overhead`, `max-autotune`) wraps the step in `torch.compile`. The recipe fields `graph_mode` / `xla_compat` are still accepted and ignored. |
| Seeding | `random`, `np.random`, `tf.random.set_seed`, `sionna.config.seed` | `random`, `np.random`, `torch.manual_seed`, `sionna.phy.config.seed` |
| Weights | h5 / pickled lists from `legacy/mdx_alan/weights`, loaded by name or order, checked by counting changed variables | `rxlab weights convert` once → `assets/weights/<name>.pt`, loaded with `load_state_dict(strict=True)`. The original files are kept for provenance. |
| Configs | `.cfg` files in `legacy/mdx_alan/config` | Same `.cfg` files, in `assets/config`. `_torch/paths.py` points there. |
| `experiment.yaml` `repo:` | `rxlab \| mdx_alan \| deep_echo` | `rxlab` only. Other values raise. |
| Result rows | `source=rxlab`, `git_sha`, `config_hash` | Same columns. `receiver_spec_hash` includes `backend: torch`, so torch rows are never summed into the TF rows already in the stores; `rxlab compare` overlays the two. |
| Goldens | `tests/golden/record.py --via legacy\|rxlab\|canonical` records counts | The TF CSVs are frozen. `record.py --via torch` writes `rxlab_torch.csv`. `compare.py` tests it against the TF CSVs with a z-test; equal counts are no longer expected. |
| Training | legacy TF `train_*.py` scripts, `utils.training_loop`, h5 checkpoints | `rxlab train <config> <system>` (`--device`, `--seed`, `--out-dir`, `--iters`, ...); `.pt` checkpoints that evaluation loads directly |
| Covariances | `*_cov_mat.npy` expected in `weights/` (absent from the repo) | Generated by `rxlab cov` into `assets/weights/` with provenance |

## 5. Call flow changes

**Before** (TF, phase 3):

```
rxlab eval <exp>
 └ Evaluator.run_task(task)
    ├ legacy.activate("rxlab") → LegacyRepo(Parameters, receivers, load_weights, simulate)
    └ legacy.runner.build()
       ├ Parameters("dummy") (mimics evaluate.py's RNG draws), Parameters(cfg)
       ├ apply_eval_overrides
       ├ SimSource(params) ─ params.transmitters / params.channel (Keras layers)
       ├ build_legacy_receiver → *Adapter(Keras receiver)
       ├ E2EModel(tf.keras.Model); warm-up call e2e(1, 1.) to create variables
       └ load_legacy_weights: _Holder(keras.Model) + h5 by-name load; fail if no variable changed
    └ sim_metrics.simulate(tf.function / jit_compile=True) → ResultStore
```

**After** (torch):

```
rxlab eval <exp>
 └ Evaluator.run_task(task)
    └ rxlab.build.build()
       ├ Parameters(cfg)   # torch; the "dummy" Parameters is gone (no TF RNG stream to align)
       ├ apply_eval_overrides
       ├ SimSource(params) ─ Sionna 2.2 Blocks, positional calls: channel(x, no)
       ├ build_receiver → *Adapter(nn.Module)  # same RxInput → RxOutput contract
       ├ E2EModel(torch.nn.Module).to(device).eval()
       ├ warm-up call e2e(1, 1.) if the recipe asks (creates the lazy Keras-like layers)
       └ load_state_dict(strict=True) from assets/weights/*.pt, else the TF file (converted on load)
    └ sim_metrics.simulate(torch.inference_mode, optional torch.compile) → ResultStore
```

What stays the same: the `RxInput` / `RxOutput` / `Batch` NamedTuples and
`check_capabilities`, the `E2EModel.call(batch_size, ebno_db) → (b, b_hat)`
contract used by `simulate`, the stop rules, per-point store writes and resume,
the presets and recipes (`graph_mode` / `xla_compat` are ignored), the importer,
`compare` and `plot`.

What changes inside the receivers: list inputs become positional arguments,
lazy Keras `build` becomes explicit layer sizes (or `Block.build`), and weight
loading is by name and strict, so a missing or misnamed parameter is an error
instead of a silent skip.
