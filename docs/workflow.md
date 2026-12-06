# rxlab workflow: from config to results

This note follows one evaluation through rxlab: what you write, which code
runs, and where to choose estimators, detectors and neural receivers. It
describes the code as of phase 3 (`docs/handoff.md`). The target design is in
`docs/unified-framework-design.md`. This note is about what runs today.

## 1. The layers

```mermaid
flowchart LR
  Y[experiment.yaml<br/>+ dotted overrides] --> E[Experiment<br/>rxlab/eval/experiment.py]
  C[legacy .cfg<br/>legacy/mdx_alan/config] --> P[Parameters<br/>rxlab/_tf/parameters.py]
  E -->|eval: overrides| P
  E -->|preset name| S[ReceiverSpec + recipe<br/>rxlab/config/presets.py]
  P --> SRC[SimSource<br/>rxlab/_nrx/sim_source.py]
  P --> RX[legacy receiver<br/>rxlab/_tf/*]
  S --> AD[adapter<br/>rxlab/receivers/legacy_adapters.py]
  RX --> AD
  SRC --> M[E2EModel<br/>rxlab/e2e.py]
  AD --> M
  W[(weights<br/>legacy/mdx_alan/weights)] --> AD
  M --> MC[MC loop<br/>rxlab/eval/sim_metrics.py]
  MC --> ST[(ResultStore<br/>experiments/*/results)]
  ST --> PL[plot / compare]
```

| Layer | Code | Imports TF |
|---|---|---|
| Experiment spec, presets, legacy `.cfg` reader | `rxlab/eval/experiment.py`, `rxlab/config/` | no |
| System, channel, transmitters (`Parameters`) | `rxlab/_tf/parameters.py`, `channel_models.py` | yes |
| Data source | `rxlab/data/`, `rxlab/_nrx/sim_source.py` | yes |
| Receivers | `rxlab/_tf/` (canonical code), `rxlab/receivers/` (protocol, adapters) | yes |
| E2E model | `rxlab/e2e.py` | yes |
| Evaluation | `rxlab/eval/evaluator.py`, `sim_metrics.py` | yes |
| Results, plots, CLI | `rxlab/results/`, `rxlab/plot/`, `rxlab/cli.py` | no |

`rxlab/_tf/` is the single TF implementation of every receiver component: a
copy of mdx_alan's `utils`, selected in phase 3 (`docs/phase3-selection.md`).
The PyTorch port (design Part 5) replaces it. Until then it is not refactored.

## 2. Call flow of `rxlab eval`

```mermaid
sequenceDiagram
  participant CLI as rxlab eval (cli.py)
  participant W as worker process (one per task)
  participant EV as evaluator.run_task
  participant B as legacy.runner.build
  participant MC as sim_metrics.simulate
  participant ST as ResultStore
  CLI->>CLI: load_experiment(yaml, overrides) -> tasks
  CLI->>W: spawn per task (receiver entry, num_tx, MCS index), one per GPU
  W->>EV: run_task(exp, task)
  EV->>ST: load stored points (resume)
  EV->>EV: needs_simulation? else stop
  EV->>EV: seed (random, numpy, TF, sionna)
  EV->>B: build(repo, cfg, preset, eval overrides, num_tx, mcs idx)
  B->>B: Parameters(cfg, system=preset) + apply_eval_overrides
  B->>B: SimSource + adapter(receiver) -> E2EModel
  B->>B: warm-up call, weight loads, num_it
  EV->>MC: simulate(e2e, snr grid, batch size, stop rule)
  loop per SNR point
    MC->>MC: e2e(batch_size, snr) -> (b, b_hat), count errors
    MC->>ST: append one shard (counts)
  end
```

Step by step, with the code that does it:

1. **`rxlab eval experiments/<study>`** (`cli.py: cmd_eval`) loads the
   experiment and expands it into tasks `key:num_tx:mcs_idx`
   (`evaluator.tasks_of`). It starts one worker subprocess per task, with
   `CUDA_VISIBLE_DEVICES` set to one GPU, and logs to `results/logs/`.
2. **`run_task`** (`evaluator.py`):
   1. It loads the stored points for this receiver, config hash, `num_tx` and
      MCS index.
   2. It replays the stop rule on them. If the sweep is already complete, it
      returns before building anything.
   3. It seeds `random`, NumPy, TF and Sionna with `seed:`.
3. **`build`** (`rxlab/legacy/runner.py`):
   1. `activate(repo)`: `repo: rxlab` loads `rxlab/_tf` in-process, while a
      legacy repo name changes into that repo's `scripts/` folder.
   2. `preset(name)` gives the `ReceiverSpec`. `legacy_recipe(name, repo)`
      gives how to run it: XLA or graph mode, batch size, warm-up, weight
      files and the `num_it` override.
   3. `Parameters(cfg, system=spec.legacy_system, num_tx_eval=...)` reads the
      `.cfg` file. `apply_eval_overrides` then applies the experiment's
      `eval:` block (channel, PRBs, speed, estimator knobs) and re-initialises
      the system.
   4. `SimSource(params, mcs_arr_eval_idx)`,
      `build_legacy_receiver(repo, params, spec, ...)`, `E2EModel(source,
      receiver)`. `E2EModel` checks at build time that the source can supply
      every genie input the receiver needs.
   5. Warm-up call `e2e(1, 1.)` to create the variables, then
      `load_legacy_weights`. It raises if a required file is missing or if
      loading changed no variable.
4. **`simulate`** (`sim_metrics.py`) is Sionna's `sim_ber`, generalised:
   - **Per point:** batches of `batch_size` until `num_target_block_errors`
     (or bit errors) or `max_mc_iter`.
   - **Across points:** the sweep stops after a point with no block error, or
     with BLER below `target_bler`.
   - **Storage:** each finished point goes to the store at once (`on_point`),
     as one Parquet shard of counts.
5. **Afterwards**:
   - `rxlab show`: what is stored.
   - `rxlab compare`: per-point z-test between sources, e.g. against
     imported legacy curves.
   - `rxlab plot`: the figures declared in `experiment.yaml`.
   - `rxlab compact`: merge the shards before committing.

Inside one Monte Carlo batch (`E2EModel.call`):

```
SimSource.sample(batch_size, snr_db) -> Batch
    bits -> PUSCH transmitter per MCS -> channel (TDL/CDL/UMi/...) -> + noise -> y
    Batch(y, no, bits, active_dmrs, mcs_ue_mask, h, x, h_ls=None)
RxInput.from_batch(batch, receiver.needs)       # genie keys only if declared
receiver(RxInput) -> RxOutput(b_hat, tb_crc, h_hat, h_hat_init, ...)
mask_active_dmrs(bits, b_hat) -> (b, b_hat)     # active DMRS ports only
```

`snr_db` is Eb/N0 when the config sets `ebno = True` (`[global]`), which is
the case for the shipped configs.

## 3. Configuration: three layers

| Layer | Where | What it sets |
|---|---|---|
| Legacy `.cfg` | `legacy/mdx_alan/config/<name>.cfg`, named per receiver by `config:` | Everything about the system and the receiver: `[system]` (PRBs, antennas, MCS list, DMRS), `[baseline]` (demapping, LDPC), `[neural_receiver]` (NRX/MDX architecture, `initial_chest`), `[training]`, `[evaluation]`, plus any receiver option. Every option of every section becomes an attribute of `Parameters`; section names do not matter. |
| `experiment.yaml` | `experiments/<study>/` | Which receivers, which config each uses, the sweep, the stop rule, and `eval:` overrides of the `.cfg` (top level, or per receiver) |
| Dotted overrides | command line | Any key of the experiment tree: `sweep.stop.max_mc_iter=300`, `receivers.mdx.eval.initial_chest=lslin` |

Later layers win. Unknown keys raise an error in `experiment.yaml`, in the
dotted overrides, and in `eval:`. Only the keys in
`rxlab/_nrx/eval_params.py` are accepted there:

- **Channel and grid:** `channel_type_eval`, `tdl_models`,
  `max_ut_velocity_eval`, `n_size_bwp_eval`, `batch_size_eval`,
  `batch_size_eval_small`, and the `cdl_*_eval` keys.
- **Estimator and detector knobs:** `initial_chest`, `cov_label`,
  `multistage_order`, `multistage_freq_window`, `multistage_freq_only`,
  `multistage_centre_cov`, `dct_*`, `ara_prb_partition`,
  `chea_prb_partition`, `chea_prb_window`, `noise_var_est`,
  `noise_var_est_scale`, `noise_var_est_chest`, `err_var_cal`, `llr_scale`.

Any other receiver option (e.g. `oampnet_num_iter`, `cnn_num_conv_channels`,
`tfm_d_model`) is set in the `.cfg` file. To vary one, copy the config under
a new name and point a receiver entry at it.

A minimal experiment:

```yaml
name: my_study
repo: rxlab                         # canonical code (default)
eval: {channel_type_eval: NTDLlow, tdl_models: [A], max_ut_velocity_eval: 56.0,
       n_size_bwp_eval: 273, batch_size_eval: 30, batch_size_eval_small: 3}
mcs_index: [9, 14, 19]              # mcs column per MCS array index
receivers:
  baseline_lslin_lmmse: {config: baselines_4x2.cfg}
  ms_f:   {preset: baseline_multistage_lmmse, config: baselines_4x2.cfg,
           eval: {multistage_order: f, multistage_freq_window: cuphy}}
  ms_sft: {preset: baseline_multistage_lmmse, config: baselines_4x2.cfg,
           eval: {multistage_order: s-f-t}}
  mdx:    {config: mdx_res_blocks2_var_mcs_it1_ext.cfg}
sweep:
  num_tx: [2]
  mcs_arr_eval_idx: [0, 1, 2]
  snr_db: {start: -6, stop: 15, step: 1}
  stop: {max_mc_iter: 2000, num_target_block_errors: 500, target_bler: 1e-4}
seed: 42
```

Per receiver entry:
- `preset` (default: the entry name) is the old `system` string.
- `key` (default: the entry name) is the `receiver_key` the rows are stored
  under. Entries that are variants of one receiver should get distinct keys,
  as `ms_f` and `ms_sft` do above.
- `config`, `eval`, `sweep`, `batch_size` and `mcs_index` override the
  experiment-level values.

Rows store a `config_hash` of (preset, config file digest, `eval`). So
changing an override starts new rows instead of mixing with old ones.

## 4. Receivers

### 4.1 One protocol

Every receiver is a `Receiver` (`rxlab/receivers/base.py`). It takes an
`RxInput` and returns an `RxOutput`, so `E2EModel` never branches on the
receiver type.

```python
RxInput(y, no, active_dmrs, mcs_ue_mask, genie={...})   # genie: only declared keys
RxOutput(b_hat, tb_crc, llr, h_hat, h_hat_init, err_var, aux_losses)
Receiver.needs  # subset of {"h_true", "x_true", "h_ls"}
```

| Genie key | Batch field | Source capability | Who needs it |
|---|---|---|---|
| `h_true` | `h` | `true_channel` | perfect-CSI baselines, MDX (passed as the legacy E2E did), deep-echo graph |
| `x_true` | `x` | `tx_grid` | `genie_da` estimator, MDX |
| `h_ls` | `h_ls` | `precomputed_ls` | MDX / NRX built with `use_h_ls=True` (Data Lake, phase 4) |

The receivers themselves are the legacy classes in `rxlab/_tf/`. A thin
adapter wraps each one and translates the call:

| Spec `type` | Adapter | Legacy class (file in `rxlab/_tf/`) | Presets |
|---|---|---|---|
| `modular` | `BaselineAdapter` | `BaselineReceiver` (`baseline_rx.py`) | `baseline_<est>_<det>` |
| `nrx` | `NRXAdapter` | `NeuralPUSCHReceiver` (`neural_rx.py`) | `nrx` |
| `mdx` | `MDXAdapter` | `MDNeuralPUSCHReceiver` (`md_rx.py`) | `mdx` |
| `hybrid` | `HybridAdapter` | `HybridPUSCHReceiver` (`hybrid_rx.py`) | `hybrid_a`, `hybrid_b` |
| `graph` | `DeepEchoAdapter` | deep-echo `DeepEcho5G` (legacy repo only) | `deep_echo`, `deep_echo_kbest` |
| `duidd` | none yet | SST `DUIDDPUSCHReceiver` | `*_duidd` |

`rxlab.config.presets.preset_names()` lists every preset, and
`preset(name)` shows its structured spec:

```python
>>> preset("baseline_cnn_nofft_kbest")
ReceiverSpec(type='modular', estimator={'type': 'cnn', 'do_fft': False}, detector='kbest', ...)
```

### 4.2 Modular receivers: `baseline_<estimator>_<detector>`

`BaselineReceiver` is an estimator followed by a detector (equaliser plus
demapper), then the TB decoder. It dispatches on the full `system` string, so
**only the combinations listed below exist**. Another pairing needs a new
branch in `baseline_rx.py` and a new preset.

| Estimator | Preset part | Class (file) | Needs | Trained weights | Main config keys |
|---|---|---|---|---|---|
| Perfect CSI | `perf_csi` | true channel (genie) | `h_true` | — | — |
| LS + linear interpolation | `lslin` | Sionna `PUSCHLSChannelEstimator(interpolation_type="lin")` | — | — | — |
| LS + nearest neighbour | `lsnn` | the same, with `"nn"` | — | — | — |
| LMMSE (Wiener) interpolation | `lmmse` | Sionna `LMMSEInterpolator` on LS, sub-band split above 100 PRB | covariances | — | `lmmse_num_prbs`, `cov_label` |
| MultiStage (delay centring + Wiener stages) | `multistage` | `MultiStageChannelEstimator` (`multistage_estimator.py`) | covariances | — | `multistage_order` (`f`, `s-f`, `f-t`, `s-f-t`; default `f`), `multistage_freq_window` (`cuphy`, `full`, `[n_in, n_out]`), `multistage_centre_cov` |
| DCT denoising | `dct` | `DCTChannelEstimator` (`dct_estimator.py`) | covariances | — | `dct_domain`, `dct_interp`, `dct_nprb`, `dct_num_keep`, `dct_max_delay`, `dct_threshold` |
| ARA (attentive residual autoencoder) | `ara` | `ARAChannelEstimator` (`ara_estimator.py`) | — | `{label}_ara[_mcs{m}]_weights` | `ara_base_channels`, `ara_use_attention`, `ara_prb_partition` |
| CNN denoiser (with / without FFT) | `cnn`, `cnn_nofft` | `CNNChannelEstimator` (`cnn_estimator.py`) | — | `{label}_cnn_weights`, `{label}_cnn_nofft_weights` | `cnn_num_conv_channels` |
| Comb CNN (pyAerial style) | `combcnn` | `CombCNNChannelEstimator` (`comb_cnn_estimator.py`) | — | `{label}_combcnn_weights` | `combcnn_comb_size`, `combcnn_do_fft`, `combcnn_residual`, `combcnn_time_interp` |
| Transformer | `tfm` | `TransformerChannelEstimator` (`transformer_estimator.py`) | — | `{label}_tfm_weights` | `tfm_d_model`, `tfm_num_heads`, `tfm_num_layers` |
| CHEA (attention), base / XL | `chea`, `cheaxl` | `CHEAChannelEstimator` (`chea_estimator.py`) | — | `{label}_chea_weights`, `{label}_cheaxl_weights` | `chea_prb_window`, `chea_prb_partition`, `chea_kwargs` |
| CHNN-NA (MDX channel network as an estimator) | `chnna` | `CHNNAChannelEstimator` (`chnna_estimator.py`) | — | `{label}_chnna_weights` | — |
| Genie data-aided | `genie_da` | `GenieDAChannelEstimator` (`genie_da_estimator.py`) | `x_true`, covariances | — | `genie_init`, `genie_n_it`, `genie_avg_f`, `genie_avg_t` |

| Detector | Preset part | Class | Trained weights | Config keys |
|---|---|---|---|---|
| LMMSE equaliser + demapper | `lmmse` | Sionna `LinearDetector` | — | `demapping_type` |
| K-best | `kbest` | Sionna `KBestDetector` | — | — (slow: uses `batch_size_eval_small`) |
| OAMP-Net2 | `oampnet` | `OFDMOAMPNet2Detector` (`oampnet_detector.py`) | `{label}_[pre]oampnet[_mcs{m}]_weights` | `oampnet_num_iter`, `oampnet_diag_load`, `oampnet_per_stream` |
| MMNet | `mmnet` | `OFDMMMNetDetector` (`mmnet_detector.py`) | `{label}_mmnet[_mcs{m}]_weights` | `mmnet_num_iter`, `mmnet_linear_type`, `mmnet_online_lr` |

Presets that exist (33):

| Estimator | `lmmse` | `kbest` | `oampnet` | `mmnet` |
|---|---|---|---|---|
| `perf_csi` | ✓ | ✓ | ✓ | |
| `lslin` | ✓ | ✓ | ✓ | ✓ |
| `lsnn` | ✓ | | | |
| `lmmse` | ✓ | ✓ | | |
| `multistage` | ✓ | ✓ | ✓ | |
| `dct` | ✓ | ✓ | | |
| `ara` | ✓ | ✓ | ✓ | |
| `cnn` | ✓ | ✓ | ✓ | |
| `cnn_nofft` | ✓ | ✓ | | |
| `combcnn` | ✓ | ✓ | | |
| `tfm` | ✓ | ✓ | | |
| `chea`, `cheaxl` | ✓ | ✓ | | |
| `chnna` | ✓ | | | |
| `genie_da` | ✓ | | | |

#### Noise variance: true or estimated

By default every receiver gets the true noise variance `no` from the source.
Modular receivers can estimate it instead
([baseline_rx.py](../rxlab/_tf/baseline_rx.py), estimators in
[noise_est.py](../rxlab/_tf/noise_est.py)). Only some settings are completely
free of the true `no`:

| Setting | Detector gets | Channel estimator gets | Free of true `no`? |
|---|---|---|---|
| `noise_var_est: genie` (default) | true `no` | true `no` | no |
| `noise_var_est: dmrs_residual` | estimate: mean \|y − Σ ĥx\|² over the DMRS REs, one value per slot (cuPHY scalar method) | true `no` | no: the estimator still uses it |
| `dmrs_residual` + `noise_var_est_chest: ls_prepass` | DMRS residual estimate | estimate from an LS pre-pass that needs no noise value | **yes** |
| `noise_var_est: dmrs_occasion_diff` | trace(R_ww)/N_rx from the difference of the LS estimates of two DMRS occasions | the same estimate | **yes**, also at full CDM load |

| Key | Where | Effect |
|---|---|---|
| `noise_var_est` | `eval:` or `.cfg` | `genie`, `dmrs_residual`, `dmrs_occasion_diff` (above) |
| `noise_var_est_chest` | `eval:` or `.cfg` | with `dmrs_residual`: `genie` (default) or `ls_prepass` |
| `noise_var_est_scale` | `eval:` or `.cfg` | scale applied to the `dmrs_residual` estimate |
| `noise_var_est_err_var` | `.cfg` only | with `dmrs_residual` and a genie estimator input: `scale` (default) rescales the estimator's error variance by nô/no; `keep` leaves it |
| `err_var_cal` | `eval:` or `.cfg` | `[alpha, beta]`: error variance becomes alpha · err_var + beta before the detector. Applied only with an estimated `no`. Useful for ARA and CNN, which pass on the uncorrected LS error variance. |

Limits:
- **Full CDM load** (every DMRS cover code in use): `dmrs_residual` and
  `ls_prepass` raise an error, because the residual holds no noise there. Use
  `dmrs_occasion_diff`. It needs two DMRS occasions
  (`dmrs_additional_position >= 1`), which the shipped configs have.
- **Perfect CSI** baselines always keep the true `no`.
- **Neural receivers:**
  - NRX never takes `no` as an input, so it is free of the true `no` by
    construction.
  - MDX uses the true `no` in its initial estimate, its LMMSE stages and its
    demapping, and has no estimated-noise option.
- **Not verified:** no golden covers the estimated-noise paths. Check them
  against `repo: mdx_alan` before quoting results.

Example, a baseline with no access to the true `no`:

```yaml
lslin_noest: {key: lslin_noest, preset: baseline_lslin_lmmse, config: baselines_4x2.cfg,
              eval: {noise_var_est: dmrs_occasion_diff}}
```

#### LLR scaling

| Key | Effect |
|---|---|
| `llr_scale` | constant LLR multiplier between detector and decoder (corrects a mis-reported post-equalisation SNR) |

Covariance matrices (`{cov_label or label}_{time,freq,space}_cov_mat.npy` in
the weights folder) come from `legacy/mdx_alan/scripts/compute_cov_mat.py`.
`Parameters` raises if they are missing.

### 4.3 Neural receivers

**NRX** (`nrx`, `neural_rx.py`) is NVIDIA's neural receiver, used as-is.
- **How it works:** an initial LS estimate, then CGNN message-passing
  iterations, then LLR readout and the TB decoder.
- **Config:** `[neural_receiver]` defines the architecture (`d_s`,
  `num_units_*`, `num_nrx_iter`, `layer_type_*`, `max_num_tx`).
  `num_nrx_iter_eval` sets the iterations used at evaluation; the recipe
  applies it after loading the weights.
- **`initial_chest`:** `ls`, or `None` to run without an initial estimate.
- **Multi-MCS models:** `mcs_var_mcs_masking = True` gives one model for
  several MCS with LLR masking. The 16x4 study uses three single-MCS models
  instead.

**MDX** (`mdx`, `md_rx.py`) is a model-driven receiver.
- **Each iteration:** data-aided LS, a channel network (CHNN), and a learned
  LMMSE stage.
- **Then:** the demapper and TB decoder.
- **Config:**
  - `arch` (e.g. `res_blocks2`);
  - `num_nrx_iter` / `num_nrx_iter_eval`;
  - positional encoding `pe_type`, `pe_d`;
  - `initial_chest`:

    | `initial_chest` | Initial estimate |
    |---|---|
    | `ls` | LS + nearest neighbour (original MDX) |
    | `lslin` | LS + linear interpolation |
    | `multistage` (`multistage_ft`) | the MultiStage estimator, with the `multistage_*` keys and covariances |
    | `None` | none |

  `initial_chest` is also an `eval:` key, so a trained MDX can be evaluated
  with a different front end without a new config, e.g.
  `receivers.mdx.eval.initial_chest=multistage`.
- **Weights:** `{label}_weights.h5`, else the config's
  `transfer_weights_path`.

**Hybrid** (`hybrid_a`, `hybrid_b`, `hybrid_rx.py`) is an NRX trunk with three
readouts trained together: LLRs, channel estimate and noise variance.
- **Path A** decodes the neural LLRs.
- **Path B** sends the neural channel estimate through classical LMMSE and
  demapping.

**MDX ablation** (`mdx_ablation`, `ablation_rx.py`) swaps MDX stages for
classical ones (CHNN vs LS/nn, MDX-LMMSE vs LMMSE). It has a preset but no
adapter and no recipe yet.

**`h_ls` input** (phase 3, from SST): MDX and NRX built with `use_h_ls=True`
take their initial estimate from `Batch.h_ls` instead of their own LS
estimator. This is for Data Lake captures, which come with a precomputed LS
estimate (phase 4).

### 4.4 Code bases: `repo:`

| `repo:` | Code | Notes |
|---|---|---|
| `rxlab` (default) | `rxlab/_tf` | Canonical. Runs in-process next to anything else. Uses mdx_alan's configs, weights and recipes. |
| `mdx_alan` | `legacy/mdx_alan/utils` | Reference implementation for the goldens. One legacy repo per process. |
| `deep_echo` | `legacy/deep_echo` | Needed for the graph receivers (`deep_echo`, `deep_echo_kbest`, `nrx_kbest`) and deep-echo configs (generic CDL, NTN). Its eval keys differ (`apply_eval_overrides_deep_echo`). |

## 5. Evaluation recipes and what is verified

Each preset carries a `LegacyEvalRecipe`, transcribed from
`legacy/mdx_alan/scripts/evaluate.py`:
- XLA (`xla_compat`, `graph_mode="xla"`) or plain graph mode;
- `batch_size_eval` or `batch_size_eval_small`;
- whether to warm up;
- which weight files go into which sub-layer
  (`_receiver._est._cnn`, `_receiver._detector.detector`, ...);
- whether covariances are needed.

These recipes reproduce a golden (`tests/golden`, seed 42, count for count):

| Preset | Golden |
|---|---|
| `baseline_lslin_lmmse` | ✓ |
| `baseline_lmmse_lmmse` | ✓ |
| `baseline_multistage_lmmse` | ✓ |
| `mdx` | ✓ |
| `nrx` | ✓ |

The other recipes are transcribed but not checked against a run. Check a new
one before quoting it:
- **Against the legacy repo:** run with `repo: mdx_alan`.
- **Against a golden:** add a golden case in `tests/golden/cases.py`.

## 6. Results

- Rows hold counts (`bit_err`, `n_bits`, `blk_err`, `n_blocks`) keyed by
  source, `receiver_key`, `config_hash`, `num_tx`, `mcs`,
  `mcs_arr_eval_idx`, `n_prb` and `snr_db`.
- BER and BLER are computed when the store is read. Repeated runs of a point
  add up, so more budget refines an estimate.
- Legacy result pickles can be imported for overlays (`rxlab import`;
  `source = legacy-import`).
- Labels, colours and markers for the figures come from
  `rxlab/plot/styles.yaml`, keyed by `receiver_key`.

## 7. Recipes for common tasks

| I want to | Do |
|---|---|
| Compare estimators with one detector | One entry per `baseline_<est>_lmmse` preset, same config |
| Compare detectors with one estimator | One entry per `baseline_lslin_<det>` preset |
| Vary a MultiStage, DCT, CHEA or noise-estimation knob | Same preset, several entries with distinct `key`, each with its own `eval:` |
| Vary a knob that `eval:` does not accept (e.g. `oampnet_num_iter`) | Copy the `.cfg` with the change, point an entry at it |
| Run a baseline without the true noise variance | `eval: {noise_var_est: dmrs_occasion_diff}` (section 4.2) |
| Evaluate MDX with another front end | `eval: {initial_chest: lslin}` (or `multistage`) |
| Fewer iterations for a trained NRX/MDX | `num_nrx_iter_eval` in the `.cfg` |
| Rerun on the reference code | `repo: mdx_alan` |
| Quick look before a full run | dotted overrides: `sweep.stop.max_mc_iter=300 sweep.snr_db.step=2` |
| Run one task | `rxlab eval <exp> --tasks mdx:2:1` |

## 8. Not covered yet

- **NMSE / channel MSE:** `E2EModel.step()` returns the channel estimate, but
  the Evaluator records only BER/BLER.
- **Training:** stays in the legacy scripts. The adapters raise on
  `training=True`, and the Trainer is built in PyTorch (Part 5).
- **Recorded data:** Data Lake and TFRecord sources are phase 4. `SimSource`
  is the only source today.
- **Unported receivers:** SST DUIDD, and `mdx_ablation` (no adapter).
