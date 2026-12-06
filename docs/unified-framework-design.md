# Unifying mdx_alan, deep-echo and site_specific_training

Proposal for a new repository that merges the three PUSCH-receiver codebases
into one framework built on five layers: **config → system/data → receiver → e2e → train / eval → plot**.

Part 1 traces the current call flow in each repo. Part 2 lists what makes them
hard to merge as they stand. Part 3 proposes the new framework. Part 4 is a
migration plan that keeps current results reproducible throughout. Part 5
covers the later move to Sionna 2.x, which replaces TensorFlow with PyTorch.

The working name for the new package is `rxlab`. Rename it as you like.

---

## Part 1: Current call flow

All three repos fork NVIDIA's `neural_rx` (NRX) and keep its skeleton:

```
.cfg file ──► Parameters(config_name, system) ──► E2E_Model(params) ──► sim_ber / training_loop
              (eval() every key as attribute;     (if/elif on system:
               builds PUSCH TX, channel;            build receiver;
               branches on system)                  route call args)
```

### 1.1 mdx_alan (this repo)

| Stage | Where | What happens |
|---|---|---|
| Config | `config/*.cfg` | `configparser`; every option `eval()`-ed and `setattr` on `Parameters` ([parameters.py:101](../utils/parameters.py#L101)). Uses `eval`, not `literal_eval`, because of values like `tf.complex64`. |
| Parameters | [utils/parameters.py](../utils/parameters.py) | Builds `PUSCHConfig`s, one `PUSCHTransmitter` per MCS, and the channel (TDL / CDL / UMi / AWGN). Branches on `system` for MDX/CHNNA extras (L333) and for LMMSE covariance loading (L369). `re_init()` changes channel, bandwidth or `num_tx` for evaluation. |
| E2E | [utils/e2e_model.py](../utils/e2e_model.py) | `__init__`: ~30 `elif system == ...` branches (L160–L390) build `BaselineReceiver`, `NeuralPUSCHReceiver`, `HybridPUSCHReceiver`, `AblationReceiver` or `MDNeuralPUSCHReceiver`. `call()`: source → per-MCS TX → mask inactive DMRS → `ebnodb2no` → topology (UMi/UMa) → channel → **second `system` dispatch** (L685–L880), where each receiver family takes different inputs. |
| Receivers | `baseline_rx.py`, `md_rx.py`, `neural_rx.py`, `hybrid_rx.py`, `ablation_rx.py` | `BaselineReceiver` makes a **third `system` dispatch**: estimator choice at L102–L500 (LS-lin/nn, LMMSE, ARA, CNN, CombCNN, CHEA, TFM, MultiStage, DCT, CHNNA, Genie, perfect) and detector choice at L507–L600 (K-best, LMMSE, OAMP-Net2, MMNet). |
| Train (E2E) | `scripts/train_neural_rx.py` → `utils.training_loop` | `E2E_Model(training=True)` returns losses. Used for MDX and NRX. |
| Train (estimators) | `train_ara.py`, `train_cnn.py`, `train_chea.py`, `train_chnna.py`, `train_oampnet.py`, `train_mmnet.py` | Each one builds `E2E_Model(training=False)`, digs out the network (`model._receiver._est._ara`), then writes its own `sample_batch` (TX → channel → LS-lin), its own effective-channel/precoding fix and its own Adam loop. |
| Eval | [scripts/evaluate.py](../scripts/evaluate.py) (1664 lines, 59 CLI flags) | `-methods` list. One copy-pasted block per method family: new `Parameters` → `set_eval_params` → `E2E_Model` → load weights (by path convention, reaching into `_receiver._est._cnn` and similar) → `sim_ber` (XLA) → pickle a positional list `[ebno, BERs, BLERs, ...]` keyed by `(sys_name, num_tx, mcs)`. |
| Plot | `eval_*/plot_*.py`, notebooks, `utils.plot_results` | Each script reads pickles by display name (`_sys_name`). Plot settings live in many scripts. |

The `system` string has about 40 values, and a new estimator has to be added to
the same three places. That is the "three-place wiring rule" in `CLAUDE.md`.

### 1.2 deep-echo

| Stage | Where | What happens |
|---|---|---|
| Config | `config/*.cfg` | Same NRX `.cfg` format, plus an `[AI Network] block_config` list that describes the receiver as a graph of blocks, and `loss_fields`. |
| Parameters / E2E | `ext/neural_rx/utils/{parameters,e2e_model}.py` | Still NRX-style `system` dispatch (`baseline_*`, `nrx`, `nrx_kbest`, `mdx`, `deep_echo`, `deep_echo_kbest`, `ch_saver`). Adds covariance provenance and validation helpers (`cov_mat_key`, `_config_digest`, `_regenerate_hint`). |
| Receiver | `receivers/deep_echo.py` → `graphs/block_graph.py::ModularGraph` | Blocks come from `blocks/registry.py` (`@register_block(needs=('sys',))`). Inputs are chosen with `feeds`: `-1` (previous), `0` (LS), `"@name"`, `"$rx_signal"`, `"$noise"`, `"$mcs_masks"`, `"$shapes"`. `"save": "channel"` / `"llr"` mark outputs. `*Loss` blocks make up the training loss. Config validation and graph rendering (`show_graph`) are included. |
| Train | `scripts/train_neural_rx.py` → `runpy` on `ext/neural_rx/scripts/train_neural_rx.py` | The NRX training loop. Channel-only training works through `ChLoss` blocks, with no separate script. |
| Eval | `scripts/evaluate_metrics.py` + `utils/sim_metrics.py` | One `sim_metrics` computes BER, BLER, MSE, NMSE and runtime. Results are a **dict of metrics** keyed by `(sys_name, num_tx, mcs)`. `load_or_transfer_weights` (in `utils/model_weights.py`) matches weight names by prefix and suggests prefixes when names differ. |
| Plot | `utils/eval_plots.py::plot_error_metric_results` | A single plotting function. |
| Sionna | `ext/sionna` submodule pinned to 0.19.2 **plus local commits** (generic parameterized CDL, Rays-interface fixes) | Not a stock install. |

### 1.3 site_specific_training (SST)

Three separate copies of NRX: `neural_rx/`, `mdx/` and `nrx_duidd/`. Each has
its own `utils/{parameters,e2e_model,channel_models,utils,onnx_utils}.py`.

| Stage | Where | What happens |
|---|---|---|
| Config | `*/config/*.cfg` | NRX format. New keys: `channel_type = 'Datalake'`, `datalake_tf_fn`, `transfer_weights_path`, `freeze_weight_name_patterns`. |
| Data | `utils/channel_models.py::DataLakeChannel` | Loads a TFRecord made from ClickHouse/Data Lake captures, cuts the 273-PRB slots into windows of `n_size_bwp` PRBs, and returns `y, h, b, h_ls, no, active_dmrs` from `get_batch`. |
| E2E | `utils/e2e_model.py` | `if channel_type != "Datalake"`: simulated TX + channel; `else`: skip TX and channel and take `y, b, h_ls` from the dataset, with `h = None`. The receiver gets the extra input `h_ls=`. |
| Receivers | NRX, MDX, and DUIDD (`nrx_duidd/utils/duidd.py::DUIDDPUSCHReceiver`, routed through `BaselineReceiver` as `lsnn_duidd`, `lslin_duidd`, `lmmse_duidd`, `perf_csi_duidd`) | |
| Train | `train_neural_rx.py` + `transfer_weights_from_h5` + `freeze_weight_name_patterns` in `training_loop` | Pretrain on UMi, then finetune on measured data. |
| Eval (sim) | `evaluate.py` | NRX-style. |
| Eval (real) | `eval_*_from_datalake*.py` | Queries ClickHouse, runs pyAerial `PuschRx` (cuPHY) as the "MMSE reference Rx", and passes the same slots through the TF receiver. Reports dataset BLER, optionally with added noise to sweep effective SNR. **Does not use `sim_ber`.** |
| Covariance | `nrx_duidd/cov_est/*` | Spatial, frequency and time covariance estimated from measured data, with noise correction. |
| Export | `export_onnx.py`, `onnx_utils.py` | ONNX / TensorRT export. |
| Sionna | 0.19.0 (DUIDD) or 0.19.2 (others), TF 2.15 | |

### 1.4 Duplicated code across the three repos

| Component | mdx_alan | deep-echo | SST |
|---|---|---|---|
| `md_rx.py` (MDX) | 2390 lines | 1827 | 2922 |
| `neural_rx.py` (NRX) | 2104 | 2088 | 3 copies, ~2100 each |
| `e2e_model.py` | 1039 | 1039 | 3 copies, 730–810 |
| `parameters.py` / `channel_models.py` | yes | yes | 3 copies each |
| MultiStage estimator | 645 | 422 | — |
| ARA | `utils/ara_estimator.py` | `blocks/ara.py` | — |
| CHEA | `utils/chea_estimator.py` (1299) | `blocks/chea.py` (1138) | — |

The MDX copies have diverged: mdx_alan has iterations, ARA front end and
OAMP; deep-echo has the block-graph refactor; SST has Data Lake inputs and
ONNX. Choosing one version per component is the main cost of the merge.

---

## Part 2: What makes the current structure hard to merge

1. **One string encodes the whole receiver.** `baseline_<estimator>_<detector>`
   is a cross product, so each new estimator adds 2–4 strings and edits in 3
   files. Variants that don't fit the pattern (`_nofft`, `genie_da`, `hybrid_a/b`,
   `mdx_ablation_N`) add more special cases.
2. **Receivers have no shared call signature.** Inputs range from `[y, no]` to
   `[y, h, no]` to `(y, active_dmrs, no, mcs_ue_mask, x, h, batch_size)`, so
   `E2E_Model.call` has to know every receiver. Genie inputs (`h`, `x`) reach
   receivers through side doors, for example `_est.x_true = ...` written from
   E2E for `genie_da`.
3. **`Parameters` does too much.** It parses the config, builds the system,
   builds the channel, loads covariances and runs receiver-specific setup, and
   evaluation then mutates it through `re_init` and about 60 CLI flags that
   repeat config keys. You can't tell from a result file which configuration
   produced it.
4. **The data source is built into E2E.** Simulated and measured data are an
   `if` inside `E2E_Model.call` (SST), not interchangeable sources.
5. **Training is split.** One loop handles E2E losses, and six bespoke scripts
   handle estimators, each re-implementing batch sampling and the
   effective-channel (precoding) target.
6. **Evaluation is copy-pasted** per method family. Results are positional
   pickles keyed by **display name**, so renaming a label breaks old plots.
7. **Weight loading fails silently.** A missing ARA/CNN file falls back to the
   identity estimator, which produces a curve that looks valid.
8. **Three Sionna setups.** mdx_alan uses stock 0.18 or 0.19.2, deep-echo a
   patched 0.19.2 submodule, SST stock 0.19.0 or 0.19.2.

---

## Part 3: Proposed framework

### 3.1 Design principles

- **Describe a receiver with a structured spec, not a string.** Keep the old
  `system` strings as presets that expand to specs.
- **Give every receiver one input and one output type.** E2E never branches on
  the receiver type.
- **Make data sources pluggable.** Sionna simulation, TFRecord datasets and
  Data Lake captures implement the same interface.
- **Store each config immutably with its results.** Overrides produce a new
  config object, and each result row stores the config hash.
- **Use one trainer and one evaluator.** Objectives and metrics are plugins.
- **Fail loudly.** Missing weights, missing covariances, or a genie input on a
  measured-data source raise an error unless explicitly allowed.
- **Stay compatible with graph and XLA mode.** Every interface that crosses
  `tf.function` uses `NamedTuple` or dicts, which `tf.nest` handles. Plain
  dataclasses don't work there. `torch.compile` also handles `NamedTuple`s, so
  the same interfaces carry over to Sionna 2.x (Part 5).
- **Keep framework-neutral code free of TensorFlow.** Config, presets,
  ResultStore, plotting, experiment specs and the weight manifest must not
  import TensorFlow, so they survive the PyTorch port unchanged.

### 3.2 Layout

```
rxlab/
├── pyproject.toml              # pins TF 2.15 + one Sionna (see 3.10)
├── rxlab/
│   ├── config/                 # schema (dataclasses) + loader (.yaml and legacy .cfg) + overrides
│   │   ├── schema.py           # SystemCfg, ChannelCfg, ReceiverCfg, TrainCfg, EvalCfg, ExperimentCfg
│   │   ├── legacy_cfg.py       # read NRX-style .cfg → ExperimentCfg (migration path)
│   │   └── presets.py          # "baseline_ara_lmmse" → ReceiverCfg(...)  (alias table)
│   ├── system/                 # pure 5G NR setup: carrier, PUSCHConfig, TX per MCS, resource grid
│   ├── channels/               # TDL, CDL (generic), NTDL/NTN, UMi/UMa; models/*.json
│   ├── data/                   # DataSource interface + implementations
│   │   ├── base.py             # Batch NamedTuple, DataSource protocol, capabilities
│   │   ├── sim.py              # SimSource: bits → TX → channel → y   (has_true_channel=True)
│   │   ├── tfrecord.py         # DatasetSource (NRX DatasetChannel)
│   │   └── datalake.py         # DataLakeSource (SST)                (has_true_channel=False)
│   ├── receivers/
│   │   ├── base.py             # Receiver protocol, RxInput / RxOutput, capability flags
│   │   ├── registry.py         # @register_receiver / @register_estimator / @register_detector
│   │   ├── modular.py          # ModularReceiver = Estimator ∘ Detector ∘ Demapper/Decoder
│   │   ├── estimators/         # ls, lmmse, multistage, dct, ara, cnn, combcnn, chea, tfm, chnna, genie, perfect
│   │   ├── detectors/          # lmmse, kbest, oampnet, mmnet, duidd
│   │   ├── neural/             # nrx.py, mdx.py, hybrid.py, graph.py (deep-echo ModularGraph)
│   │   └── blocks/             # deep-echo block registry + blocks (ResNet, MDELAN, CHEAStack, LS, LMMSE, ...)
│   ├── e2e.py                  # E2EModel(source, receiver, metrics): no receiver-specific branches
│   ├── train/
│   │   ├── trainer.py          # one loop: XLA step, LR schedule, checkpoints, TensorBoard
│   │   ├── objectives.py       # BitBCE, ChannelMSE/Huber, Composite, receiver-provided losses
│   │   └── transfer.py         # load_or_transfer (deep-echo prefix matching) + freeze patterns (SST)
│   ├── eval/
│   │   ├── sweep.py            # grid over channel × num_tx × mcs × n_prb × snr
│   │   ├── sim_metrics.py      # generalized sim_ber: BER/BLER/MSE/NMSE/runtime, early stop
│   │   ├── realdata.py         # Data Lake dataset-BLER evaluator; pyAerial reference Rx adapter
│   │   └── latency.py          # per-stage latency (from eval_16x8_cdlc/latency_*.py)
│   ├── results/store.py        # ResultStore: tidy rows (parquet/CSV), resume, query
│   ├── plot/                   # figure specs → matplotlib; one label/style table
│   ├── weights/store.py        # WeightStore: manifest-based discovery
│   ├── cov/                    # covariance generation (sim) + estimation (measured, SST cov_est)
│   ├── export/                 # ONNX / TRT
│   └── cli.py                  # rxlab train | eval | plot | cov | export | show
├── configs/
│   ├── system/                 # 4x2_tdla.yaml, 16x8_cdlc_mu.yaml, aerial_273prb.yaml ...
│   ├── receiver/               # mdx_it2.yaml, nrx_large.yaml, chea16d.yaml, lslin_lmmse.yaml ...
│   └── train/                  # e2e_default.yaml, estimator_mse.yaml, finetune_datalake.yaml
├── experiments/                # replaces eval_*/ : one folder per study
│   └── 16x8_cdlc_chea/
│       ├── experiment.yaml     # system + receivers + sweep + figures
│       ├── results.parquet
│       └── figs/
└── tests/                      # golden-BLER regression + unit tests per estimator/detector
```

### 3.3 Config: layered, typed, overridable

Split the current single `.cfg` into composable parts. An experiment refers to
the parts by name and overrides individual fields:

```yaml
# experiments/16x8_cdlc_chea/experiment.yaml
system: 16x8_cdlc_mu            # configs/system/16x8_cdlc_mu.yaml
channel: {type: CDL, models: [C], delay_spread: 300e-9, max_ut_velocity: 3}

receivers:
  lslin_lmmse:  {preset: baseline_lslin_lmmse}
  ms_lmmse:     {estimator: {type: multistage, order: f, freq_window: cuphy}, detector: lmmse}
  chea_lmmse:   {estimator: {type: chea, prb_window: 42, weights: auto}, detector: lmmse,
                 llr_scale: 1.4}
  mdx_it2:      {type: mdx, config: configs/receiver/mdx_it2.yaml, weights: auto}
  echo_mdelan:  {type: graph, block_config: configs/receiver/mdx_ntn_mdelan2f.yaml}

sweep:
  num_tx: [8]
  mcs_index: [9, 14]
  n_size_bwp: [32]
  snr_db: {start: -5, stop: 15, step: 1}
  stop: {target_bler: 1e-3, num_target_block_errors: 500, max_mc_iter: 500}

figures:
  - {name: bler_vs_snr, metric: bler, x: snr_db, hue: receiver, facet: mcs_index}
```

- **Schema:** dataclasses with defaults. Unknown keys are an error, so a typo
  can't silently take the default.
- **Loader:** [OmegaConf](https://omegaconf.readthedocs.io) structured configs
  give layering, interpolation and dotted CLI overrides
  (`rxlab eval exp.yaml sweep.snr_db.start=-8 receivers.chea_lmmse.llr_scale=1.2`).
  These overrides replace the 59 `evaluate.py` flags. Full Hydra is optional:
  its multirun is useful, but it changes the working directory and adds weight.
  Start without it.
- **Legacy reader:** `legacy_cfg.py` reads existing `.cfg` files, so all three
  repos' configs keep working during migration.
- **`dtype = tf.complex64`** and similar values become strings in YAML
  (`complex64`), which removes the need for `eval()`.

### 3.4 Data layer

```python
class Batch(NamedTuple):           # tf.nest-compatible, so it crosses tf.function
    y: tf.Tensor                   # [B, num_rx, num_rx_ant, num_sym, fft]
    no: tf.Tensor                  # [B] or broadcastable
    bits: tf.Tensor                # [B, num_tx, tb_size]  (labels)
    active_dmrs: tf.Tensor         # [B, num_tx]
    mcs_ue_mask: tf.Tensor         # [B, num_tx, num_mcs]
    h: Optional[tf.Tensor]         # true channel (sim only)
    h_eff: Optional[tf.Tensor]     # post-precoding target for estimators
    x: Optional[tf.Tensor]         # transmitted grid (sim only; genie)
    h_ls: Optional[tf.Tensor]      # precomputed LS (Data Lake TFRecords)

class DataSource(Protocol):
    capabilities: frozenset        # {"true_channel", "tx_grid", "snr_control", "precomputed_ls"}
    def sample(self, batch_size, snr_db, num_tx=None, mcs=None) -> Batch: ...
```

- `SimSource` takes over what `E2E_Model.call` does today up to the channel:
  the source, the per-MCS TX mix, DMRS masking, `ebnodb2no`, the UMi/UMa
  topology update and the AWGN special case. It also computes `h_eff`, so the
  precoding fix in `train_ara.py` lives in one place.
- `DataLakeSource` wraps SST's `DataLakeChannel`. It sets `snr_control` only
  when noise injection is on (the SST effective-SNR sweep).
- When a receiver or metric needs a capability the source lacks, the error is
  raised at **build time**. Examples: NMSE on measured data, or a genie
  estimator on measured data.

### 3.5 Receiver layer

One protocol for every receiver:

```python
class RxInput(NamedTuple):
    y; no; active_dmrs; mcs_ue_mask
    genie: dict                    # only the keys the receiver declared in `needs`

class RxOutput(NamedTuple):
    llr: tf.Tensor                 # or b_hat if the receiver decodes internally
    b_hat: Optional[tf.Tensor]
    tb_crc: Optional[tf.Tensor]
    h_hat: Optional[tf.Tensor]     # final channel estimate (for NMSE)
    h_hat_init: Optional[tf.Tensor]
    err_var: Optional[tf.Tensor]
    aux_losses: dict               # e.g. deep-echo ChLoss/LLRLoss, MDX per-iteration losses

class Receiver(tf.keras.layers.Layer):
    needs: frozenset = frozenset()              # {"h_true", "x_true", "cov_mats", "h_ls"}
    trainable_parts: dict[str, tf.Module] = {}  # {"estimator": ..., "detector": ...}
    def call(self, inp: RxInput, training=False) -> RxOutput: ...
```

Receiver families:

| `type` | Built from | Replaces |
|---|---|---|
| `modular` | `estimator` + `detector` (+ optional `llr_scale`, `err_var_cal`, `noise_var_est`) | the whole `baseline_*` family and `BaselineReceiver`'s two dispatches |
| `mdx` | `MDNeuralPUSCHReceiver` adapter | `mdx`, `mdx_ablation` (ablation flags become fields) |
| `nrx` | `NeuralPUSCHReceiver` adapter | `nrx`, `nrx_kbest` |
| `hybrid` | NRX trunk + modular detector | `hybrid_a/b` |
| `graph` | deep-echo `ModularGraph` on `block_config` | `deep_echo`, `deep_echo_kbest` |
| `duidd` | `DUIDDPUSCHReceiver` | `*_duidd` |

Estimators and detectors register themselves:

```python
@register_estimator("chea", needs={"weights"})
class CHEAEstimator(Estimator):
    def __call__(self, y, no, ctx) -> tuple[h_hat, err_var]: ...

@register_detector("lmmse")
class LMMSEDetector(Detector): ...
```

**Adding an estimator then takes one file and one decorator.** That replaces the
three-place wiring rule. `preset("baseline_cnn_nofft_kbest")` expands to
`{estimator: {type: cnn, do_fft: False}, detector: kbest}`, so old scripts and
result labels still resolve.

**Relationship to deep-echo blocks.** The block graph and the
estimator/detector registry work at different levels, and both are kept. A
`graph` receiver is a full receiver defined by blocks. An estimator can also be
`{type: graph, block_config: [...]}` and plug into a `modular` receiver. Then a
CHEA written as blocks can run with K-best or OAMP-Net without new code.

### 3.6 E2E model

```python
class E2EModel(tf.keras.Model):
    def __init__(self, source: DataSource, receiver: Receiver, objective=None):
        check_capabilities(source, receiver, objective)   # fail at build time
    def call(self, batch_size, snr_db, training=False):
        b = self.source.sample(batch_size, snr_db)
        out = self.receiver(RxInput.from_batch(b, self.receiver.needs), training)
        if training:
            return self.objective(b, out)                 # scalar + logs
        return b, out                                     # metrics computed outside
```

There are no `system` branches. The masking of inactive DMRS ports, now done in
E2E for each family separately, becomes one helper applied to `RxOutput`.

### 3.7 Training

One `Trainer`, configured by three choices:

- **What to train:** `train.trainable: "estimator"`, `"detector"` or `"all"`, a
  path into `receiver.trainable_parts`, plus `freeze_patterns` (SST).
- **Objective:** `bit_bce` (NRX/MDX), `channel_mse` / `channel_huber` against
  `h_eff` (ARA, CNN, CHEA, CHNNA), `receiver_losses` (deep-echo `*Loss` blocks,
  MDX iteration losses), or a weighted `composite`.
- **Initial weights:** `init_from: <weights-id or path>`, using deep-echo's
  `load_or_transfer_weights` with prefix matching (SST transfer learning and
  deep-echo `start_token_*`).

Data comes from any `DataSource`, so pretraining on UMi and finetuning on Data
Lake use the same command with different `train.source`. The six
`train_<estimator>.py` scripts become six small YAML files.

### 3.8 Evaluation and results

- **Evaluator** = receivers × sweep grid, with Monte Carlo and early stopping.
  It generalizes deep-echo's `sim_metrics`, so BLER and NMSE come from the
  same run. It builds one `E2EModel` per (receiver, grid point that changes
  shapes) and reuses the compiled graph across SNR points. It calls
  `tf.keras.backend.clear_session()` between receivers, as `evaluate.py` does
  today.
- **ResultStore** writes tidy rows, one per grid point:

  | run_id | experiment | receiver_key | receiver_spec_hash | weights_hash | config_hash | git_sha | channel | num_tx | mcs | n_prb | snr_db | bit_err | n_bits | blk_err | n_blocks | mse | nmse | runtime_ms |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

  BER and BLER are computed from the counts when read, so runs that were
  stopped and resumed combine exactly. Resuming skips rows that already exist.
  Rows are keyed by `receiver_key` and spec hash, **never by display label**.
- **Real-data evaluator** (`eval/realdata.py`) writes to the same store, with
  `channel = "datalake:<db>"` and `snr_db` set to the effective SNR. The
  pyAerial reference Rx is a `Receiver` adapter, so it appears in the same
  plots. ClickHouse and pyAerial are an optional extra dependency
  (`pip install rxlab[aerial]`).
- **Importer** for existing results: reads mdx_alan's positional pickles and
  deep-echo's metric dicts into the store, so current curves can be plotted
  with new ones.

### 3.9 Plotting

`figures:` in `experiment.yaml` declares queries on the ResultStore, as in 3.3.
Display labels, colours and markers live in one `plot/styles.yaml` keyed by
`receiver_key`. `rxlab plot experiments/16x8_cdlc_chea` regenerates all
figures. Notebooks read the store through `rxlab.results.load(...)` and don't
parse pickles themselves.

### 3.10 Weights, covariances and environment

- **WeightStore:** `weights/<receiver_key>/<spec_hash>/{weights.h5|pkl, manifest.json}`.
  The manifest records the receiver spec, train config, source, step, final
  loss/NMSE and git sha. `weights: auto` resolves through the spec hash. If no
  match exists, it raises an error unless `allow_untrained: true`. This removes
  the silent identity-estimator fallback.
- **Covariances:** use deep-echo's `cov_mat_key` and provenance approach
  (config digest stored with the `.npy`, and an error with a regenerate hint on
  mismatch). Put SST's estimation from measured data next to it in `cov/`.
- **Environment during integration:** pin **TF 2.15 + Sionna 0.19.2**, the
  version both deep-echo and SST already use. Keep deep-echo's Sionna fork as a
  submodule, since its generic CDL and Rays fixes are used. Move mdx_alan off
  0.18. The aarch64 path (`tf-keras`, `TF_USE_LEGACY_KERAS=1`) is set
  automatically in `rxlab/__init__.py`, not in each script. This pin is
  temporary: the target is Sionna 2.x on PyTorch (Part 5), and that move
  touches **all** model code, not only the modules that import Sionna.

### 3.11 Overall flow

```mermaid
flowchart LR
  subgraph Config
    Y[experiment.yaml<br/>+ CLI overrides] --> C[ExperimentCfg<br/>immutable, hashed]
  end
  C --> S[system/<br/>carrier, TX per MCS]
  C --> D{DataSource}
  S --> D
  D -->|sim| DS[SimSource<br/>TDL/CDL/UMi/NTN]
  D -->|recorded| DT[TFRecord / DataLake]
  C --> R[Receiver registry]
  R --> RM[modular: estimator ∘ detector]
  R --> RN[mdx / nrx / hybrid / duidd]
  R --> RG[graph: deep-echo blocks]
  DS & DT --> E[E2EModel]
  RM & RN & RG --> E
  W[(WeightStore)] --> E
  E -->|training| T[Trainer<br/>objective, freeze, transfer]
  T --> W
  E -->|inference| V[Evaluator<br/>sweep, sim_metrics, realdata]
  V --> RS[(ResultStore)]
  RS --> P[plot/ + notebooks]
```

---

## Part 4: Migration plan

Throughout, compare results against **golden numbers** from the current repos
before deleting anything from them.

| Phase | Work | Exit check |
|---|---|---|
| 0. Baseline | Create the repo, pin the environment, copy `system/` and `channels/` (from deep-echo, since its CDL is the most general). Record golden BLER at 3 SNR points with fixed seeds for: `baseline_lslin_lmmse`, `baseline_lmmse_lmmse`, `baseline_multistage_lmmse`, `mdx` (mdx_alan weights), `nrx`, `deep_echo` (chea16d, mdx_ntn), and SST MDX on one TFRecord. | Goldens reproduce in the old repos under Sionna 0.19.2. |
| 1. Wrap | `Receiver` protocol + `RxInput`/`RxOutput`. **Adapters** around the existing `BaselineReceiver`, `MDNeuralPUSCHReceiver`, `NeuralPUSCHReceiver`, `DeepEcho5G` and `DUIDDPUSCHReceiver`, without rewriting their internals. `SimSource` + `E2EModel`. Preset table for all old `system` strings. Legacy `.cfg` reader. | Every golden matches within Monte Carlo error. |
| 2. Evaluate | `Evaluator`, `ResultStore`, pickle importer, `plot/`. Port two `eval_*` studies to `experiments/`. | Old and new curves overlay. |
| 3. Deduplicate | Choose one canonical MDX (mdx_alan's, which has iterations, ARA front end and OAMP), adding SST's `h_ls` input path. Choose one NRX, one CHEA, one MultiStage and one ARA (compare the mdx_alan and deep-echo versions on goldens). This is a *selection*, not a rewrite: the chosen TF code stays as it is until Part 5. | Goldens still match with only one copy of each component left. |
| 4. Real data (sim side) | `DataLakeSource` and the real-data evaluator wired to the existing TF receivers, so SST results enter the ResultStore. | Reproduce one SST paper table (dataset BLER, MDX pretrained vs finetuned). |

Phases 0–4 stay on TensorFlow. The unified `Trainer`, the `WeightStore`, the
split of `BaselineReceiver` into `estimators/` and `detectors/`, and the
registration of deep-echo blocks move into Part 5 and are built **directly in
PyTorch**, so none of them is written twice. Until then, keep training with the
existing TF scripts.

Port the oldest, most-shared code first (system, channels, LS/LMMSE). Port the
research-heavy estimators last, once the regression harness is in place.

### Licensing

- `neural_rx.py`, `e2e_model.py`, `parameters.py`, `utils.py`,
  `baseline_rx.py`, `onnx_utils.py` and the SST scripts derived from NRX carry
  **NvidiaProprietary** headers. Keep them, keep NRX-derived files
  identifiable (for example a `rxlab/_nrx/` subpackage during migration), and
  check NVIDIA's terms before making the new repo public.
- The SST measurement datasets are under the CAEZ license (attribution
  required, redistribution restricted). Keep TFRecords and Data Lake dumps out
  of git and refer to them by path or download script.
- deep-echo and SST name their authors (Abdollahpour; Baytekin/Wiesmayr) and
  carry `CITATION.cff` files. Keep the attribution for code ported from them.

---

## Part 5: Sionna 2.x migration

### 5.1 What changes

Sionna 2.0 (March 2026) moved the PHY and SYS packages from TensorFlow to
**PyTorch**. Sionna's public API stays the same as 1.x, but its blocks are now
`torch.nn.Module`s, precision and device are set through `sionna.phy.config`,
and TensorFlow weights do not carry over
([release notes](https://github.com/NVlabs/sionna/releases)).

There are two separate jumps from where the three repos are today:

| Jump | Kind of change | What it touches |
|---|---|---|
| 0.18 / 0.19 → 1.x | API reorganisation, still TensorFlow | Imports move under `sionna.phy.*` (for example `sionna.utils`, `sionna.channel`, `sionna.nr`, `sionna.ofdm`). The Keras `Layer` base class becomes Sionna's `Block`. `sim_ber` and the helpers move with their packages. |
| 1.x → 2.x | Framework port | All of our own TensorFlow code, listed in 5.2. "Same API" covers only the calls into Sionna. |

### 5.2 Code that must be rewritten in PyTorch

| Area | Current TF code | PyTorch replacement |
|---|---|---|
| Neural receivers | `md_rx.py`, `neural_rx.py`, `hybrid_rx.py` (Keras layers, grouped/depthwise convs) | `nn.Module`s; grouped convs map to `nn.Conv2d(groups=...)`. Watch channels-last vs channels-first layout. |
| Learned estimators | ARA, CNN, CombCNN, CHEA, TFM, CHNNA, DCT | `nn.Module`s registered as estimators |
| Unfolded detectors | OAMP-Net2, MMNet, DUIDD | `nn.Module`s registered as detectors |
| deep-echo | `blocks/*`, `graphs/block_graph.py`, `blocks/registry.py` | Same registry and `feeds` scheme on `nn.Module`. The config format does not change. |
| Graph mode | `tf.function`, `jit_compile=True`, `sim_ber(graph_mode="xla")` | `torch.compile`. Inputs that change shape (`n_size_bwp`, `num_tx`) cause recompiles, so compile once per sweep grid point, as with XLA today. |
| Training | `utils.training_loop`, `train_*.py`, `GradientTape` | The unified `Trainer` (3.7), written in PyTorch from the start |
| Weights | h5 (NRX/MDX) and pickled `get_weights()` lists (ARA/CNN) | `state_dict` files under the WeightStore manifest (3.10). Retrain, or convert (5.4). |
| Data | `tf.data.TFRecordDataset` (SST `DataLakeChannel`, NRX `DatasetChannel`) | Read TFRecords with a small parser, or convert once to `.npz`/`safetensors` shards behind a `torch.utils.data.Dataset`. |
| Sionna fork | deep-echo `ext/sionna` patches (generic CDL, Rays fixes) | Re-apply on a 2.x fork or propose them upstream. Check first whether 2.x already includes an equivalent. |
| Export | `onnx_utils.py`, TF → ONNX | `torch.onnx.export`, which is usually simpler than the TF path |
| Real-data eval | pyAerial plus TF receiver; cupy ↔ TF copies | pyAerial plus PyTorch receiver. cupy ↔ torch can exchange buffers without copying through DLPack. |

Code that needs no change, provided the rule in 3.1 is followed: config schema,
presets, ResultStore, plotting, experiment specs, WeightStore manifest format,
covariance `.npy` files and their provenance keys, and the Data Lake extraction
scripts that write TFRecords.

### 5.3 Order of work

Prerequisite: Part 4 phases 0–4 are done. Golden results are recorded on TF,
and only one copy of each component remains.

| Step | Work | Exit check |
|---|---|---|
| 5a. Optional stepping stone | Move the TF code from Sionna 0.19.2 to 1.2 (the last TF release). Fix imports and `Layer` → `Block`. | Goldens match within Monte Carlo error. This separates the API renames from the framework swap. Skip it to save time and absorb the renames in 5b. |
| 5b. Foundations | Sionna 2.x environment; `system/`, `channels/` (re-apply the CDL patches), `SimSource`, `E2EModel`, `Evaluator` on PyTorch. | Channel statistics match TF on the same configs: per-path power, delay spread, and the frequency/time/space covariances that `compute_cov_mat.py` produces. |
| 5c. Classical receivers | LS, LMMSE, MultiStage, K-best, LMMSE detection, as `estimators/` and `detectors/` (the `BaselineReceiver` split from 3.5). | BLER goldens for `baseline_lslin_lmmse`, `baseline_lmmse_lmmse`, `baseline_multistage_lmmse`, `baseline_perf_csi_*`. These receivers have no weights, so any difference is a port bug. |
| 5d. Trainer + WeightStore | PyTorch `Trainer`, objectives, transfer and freeze, manifest-based WeightStore. | ARA retrained in PyTorch reaches the TF NMSE at the same step count. |
| 5e. Learned estimators and detectors | ARA, CNN, CHEA, CHNNA, OAMP-Net2, MMNet; deep-echo blocks and graph receiver. | Per-estimator NMSE vs SNR matches TF, then BLER goldens. |
| 5f. MDX and NRX | Canonical MDX (iterations, ARA front end) and NRX. | BLER goldens; parameter count and per-stage latency compared with TF. |
| 5g. Real data and export | `DataLakeSource`, finetuning, pyAerial evaluator, ONNX/TRT export. | The SST table from phase 4 is reproduced. |
| 5h. Retire TF | Remove the TF code paths and the 0.19.2 pin. | All `experiments/` regenerate from PyTorch results. |

During 5b–5g, both backends can live in one repo: `rxlab/tf/` holds the frozen
TF receivers, and the registry selects `backend: tf | torch` per receiver. The
Evaluator and ResultStore are shared, so the TF and PyTorch curves of one
receiver can be plotted on the same figure. The `backend` field goes into the
receiver spec hash, so results from the two backends are never mixed up.

### 5.4 Weights: retrain or convert

- **Retrain** when the model trains in hours (ARA, CNN, CHEA, the small MDX
  configs). The goldens show whether the retrained model matches.
- **Convert** when retraining is expensive (NRX large, models finetuned on
  measured data whose original run is hard to repeat). Write one converter per
  layer type and test it on a single layer: feed the same input to the TF and
  PyTorch layer and compare outputs to ~1e-6. Known traps:
  - Conv kernel layout: TF `HWIO` vs PyTorch `OIHW`. Grouped and depthwise
    convs need the group dimension reshaped too.
  - Dense layers: TF `[in, out]` vs PyTorch `[out, in]`.
  - Layout of activations: TF channels-last vs PyTorch channels-first, which
    also changes how flatten and reshape order elements.
  - Normalisation: BatchNorm epsilon and momentum defaults differ;
    LayerNorm axes must match.
  - Real/imaginary handling: TF code that splits complex tensors into a last
    dimension of size 2 must keep the same order.
  - Variables that are not Keras weights (for example learnable LMMSE
    error-variance scales stored as `tf.Variable`) are missed by
    `get_weights()`-based tools; list them by name.

### 5.5 Risks and checks

- **Numerical differences.** Different random-number generators mean exact
  bit-level matches are impossible. Compare BLER within Monte Carlo confidence
  intervals, and compare NMSE on a fixed validation set saved to disk once and
  read by both backends.
- **Memory.** One forum user reports much higher memory use under 2.x,
  attributed to large temporary tensors from broadcasting in compiled graphs
  ([thread](https://forums.developer.nvidia.com/t/sionna-2-0-pytorch-native-same-api/364087));
  unconfirmed. Measure peak memory in step 5b on the largest setups (16x8 MU,
  273 PRB) before porting receivers.
- **Speed.** Compare per-SNR-point evaluation time with XLA. The SNR ranges and
  iteration budgets in the `bler-sweep-snr-range` skill assume today's speed.
- **aarch64 / GB10.** TF is CPU-only on this machine today. Check whether a
  CUDA-enabled PyTorch build supports GB10. If it does, GPU training there is
  an extra benefit of the port.
- **Licensing.** Rewriting NRX-derived code in PyTorch is still derived from
  NRX. Keep the NVIDIA headers on ported files.

---

## Summary

| Today | Proposed |
|---|---|
| `system` string, ~40 values, 3-file wiring | `ReceiverCfg` (modular / mdx / nrx / graph / duidd) + registry; strings kept as presets |
| Mutable `Parameters` + `re_init` + 59 CLI flags | Immutable typed config, YAML layers, dotted overrides, hash stored with results |
| Sim vs Data Lake as an `if` inside E2E | `DataSource` with capability checks |
| Receiver-specific call routing in E2E | One `RxInput` → `RxOutput` contract |
| 1 E2E loop + 6 estimator trainers | One `Trainer` + objectives + transfer/freeze |
| Copy-pasted eval blocks, positional pickles keyed by display name | `Evaluator` + tidy `ResultStore` keyed by spec hash, resumable |
| Silent identity fallback for missing weights | `WeightStore` manifest; error unless `allow_untrained` |
| `eval_*/` folders of scripts, pickles and PNGs | `experiments/<study>/experiment.yaml` → results → figures |
| 3 Sionna setups | TF 2.15 + Sionna 0.19.2 (deep-echo fork) during integration, then Sionna 2.x on PyTorch |
| Integration and backend change mixed | Integrate and deduplicate on TF first, then port one component at a time, each checked against TF goldens |
