# Handoff: state of the rxlab migration (2026-12-05)

> **Sionna 2.2 / PyTorch port (2026-12-06):** this repo is the port. All
> receivers are ported; training is not yet. Status and validation are in
> [sionna2-migration-plan.md, section 2.5](sionna2-migration-plan.md#25-status-2026-12-06).
> The rest of this note describes the TF-era phases.

The first session ran in `~/Git/mdx_alan`. This note records what it did and
decided, so work can continue from `~/Git/rxlab`. The plan itself is in
[unified-framework-design.md](unified-framework-design.md).

## Done

- **Design doc** written: call flow of the three repos (Part 1), problems
  (Part 2), framework (Part 3), migration phases 0–4 on TensorFlow (Part 4),
  Sionna 2.x / PyTorch port (Part 5).
- **Source repos committed and pushed:**
  - mdx_alan: `1c7a77e` on `cdl-16x8-mu` (local commit; check whether it is pushed)
  - deep-echo: `8db7eac` on `main`, pushed
  - site_specific_training: unchanged, `772c557`
- **rxlab created** and pushed to `git@github.com:tsaichanglan/rxlab.git` (private):
  - `legacy/mdx_alan` (from `cdl-16x8-mu`), `legacy/deep_echo`, `legacy/site_specific_training`,
    each with full history rewritten under its folder (`git log -- legacy/<name>/...` works).
  - deep-echo's `8db7eac` was applied later as rxlab commit `e22279c`.
  - Weights in Git LFS: `**/weights/**`, `**/experiment_weights/**`, `*.h5`, `*.npz`, `*.onnx`.
  - Submodule `legacy/deep_echo/ext/sionna`: patched Sionna 0.19.2, now at
    `3069543` on `github.com/tsaichanglan/sionna` branch `rxlab-v0.19.2`
    (Abdollahpour's `mhd-v0.19.2` at `33d1d57` plus the `tdl.py` fix below).
  - Empty `rxlab/` package skeleton, `pyproject.toml` (TF 2.15), README, CLAUDE.md.

## Decisions

| Decision | Reason |
|---|---|
| Integrate on TF + Sionna 0.19.2 first, then port to Sionna 2.x (PyTorch) | Golden results must come from the code that produced existing results; port one copy of each component, not three. |
| Build the unified Trainer and WeightStore directly in PyTorch (Part 5), not in TF | Avoid writing them twice. Keep using the legacy TF training scripts until then. |
| `legacy/` is the reference implementation | Change it only for bug fixes; delete each folder once ported and checked against goldens. |
| `cuphy_oampnet/` is excluded from rxlab (removed from history, in `.gitignore`) | User's choice; it stays in the mdx_alan repo. |
| Repo is private | NVIDIA License is non-commercial only; imported code has other authors (Abdollahpour; Baytekin/Wiesmayr). |
| Measurement data (TFRecords, Data Lake dumps) never committed | CAEZ dataset license restricts redistribution. |

## Environment notes

- All four repos use SSH remotes. The HTTPS token stored in git's credential
  store cannot create repos or push (403). `gh` is not installed.
- `git-filter-repo` is installed in `~/.local/bin`.
- After a fresh clone: `git lfs install`, `git submodule update --init`,
  `pip install -e legacy/deep_echo/ext/sionna`, `pip install -e ".[dev]"`.
- New commits made in `~/Git/deep-echo` or `~/Git/site_specific_training` do
  not flow into rxlab automatically: apply them as a patch under
  `legacy/<name>/` (`git format-patch --binary` + `git apply --directory=...`,
  then `git add` so LFS rules apply). Prefer doing new work in rxlab.
- The mdx_alan skills (`bler-sweep-snr-range`, `mdx-receiver-eval`) are at
  `legacy/mdx_alan/.claude/skills/` and are not loaded from the rxlab root.
  Adapt them once rxlab has its own run commands.

## Phase 0 status (2026-12-04)

**Environment.** Conda env `rxlab` (`~/.conda/envs/rxlab`), cloned from
`nrx_alan`: TF 2.15.0, patched Sionna 0.19.2 installed editable from the
submodule, `pip install -e ".[dev]"`, plus `clickhouse-connect` (SST
`neural_rx/utils/channel_models.py` imports it at module level, even for
simulation).

**Submodule fix (committed 2026-12-06).** Abdollahpour's
`sionna/channel/tr38901/tdl.py` has an unused `import core.runtime`, which only
resolves inside deep-echo; `import sionna` failed everywhere else. The import
is commented out in commit `3069543` on our fork (`tsaichanglan/sionna`,
branch `rxlab-v0.19.2`), and `.gitmodules` points there. After pulling, run
`git submodule sync && git submodule update` to switch an existing checkout.

**Legacy code under 0.19.2.**

| Code | Status |
|---|---|
| mdx_alan `evaluate.py` | runs unchanged: baselines, MultiStage, MDX, NRX |
| deep-echo `evaluate_metrics.py` | runs unchanged (LS/lin, MDX). Its MultiStage runs out of GPU memory at 273 PRB even with 3-slot batches (`delay_centred_interpolator/Tile_1`); its own evals use 10/22 PRB. Relevant for the phase 3 choice of MultiStage. |
| SST `mdx/` | runs; no weights in the repo, so MDX is untrained |
| SST `nrx_duidd/` | DUIDD sim runs (`duidd_aerial_12.cfg`; `duidd_aerial.cfg` is stale, lacks `num_layers`). `../results/` must exist. |
| SST `neural_rx/` | builds and runs a forward pass; stops at `load_weights` (no weights) |

**Goldens.** `tests/golden/` (see its README): `record.py` runs the legacy
scripts with seed 42 and a fixed MC budget (6000 blocks per point) and writes
`goldens.csv` in ResultStore shape (counts). Setup: 4x2, NTDLlow TDL-A,
273 PRB, 2 UEs, MCS 14. Recorded: `baseline_lslin_lmmse`,
`baseline_lmmse_lmmse`, `baseline_multistage_lmmse`, `mdx`, `nrx` (mdx_alan) and
the deep-echo copies of `baseline_lslin_lmmse` and `mdx`. Repeating a case
with the same seed gives identical counts, and the deep-echo copies match the
mdx_alan ones almost count for count (same random stream). Against the
Sionna 0.18 curves in `legacy/mdx_alan/eval_4x2_tdla`, MDX, NRX and LS/lin agree
within MC error (|z| ≤ 1.4, one LS/lin point at z = 2.8).

**Missing inputs (goldens not recorded):** deep-echo `chea16d` and `mdx_ntn`
weights, the QuaDRiGa NTN `.mat` files, SST weights and TFRecords. None of
them is on this machine.

### Open questions

1. (Settled 2026-12-06: the `tdl.py` fix is on our fork.) Optionally offer it
   upstream to `Mahdi-Abdollahpour/sionna`.
2. Where the deep-echo and SST weights and data are, so the remaining goldens
   can be recorded.

## Phase 1 status (2026-12-04)

Exit check met for every golden that exists: all 21 points of
`tests/golden/goldens.csv` reproduce through the rxlab path
(`python tests/golden/record.py --via rxlab`, then `compare.py`). For the
mdx_alan cases the block-error counts are identical and bit errors differ by
at most 4 bits out of millions; the deep-echo cases are a few blocks apart
(|z| <= 0.07), because deep-echo's own E2E graph has extra ops.

| Piece | Where |
|---|---|
| `RxInput` / `RxOutput` / `Receiver`, capability check | `rxlab/receivers/base.py` |
| `Batch`, `DataSource` | `rxlab/data/base.py` |
| `SimSource` (NRX-derived; same op order as legacy `E2E_Model.call`, plus deep-echo's CFO hook) | `rxlab/_nrx/sim_source.py`, re-exported by `rxlab/data/sim.py` |
| `E2EModel` (no receiver branches) | `rxlab/e2e.py` |
| Adapters: Baseline, MDX, NRX, Hybrid, DeepEcho | `rxlab/receivers/legacy_adapters.py` |
| Presets for all old `system` strings (`ReceiverSpec`) + legacy eval recipes per (repo, system) | `rxlab/config/presets.py` |
| `.cfg` reader without `eval()` (all 245 legacy configs parse) | `rxlab/config/legacy_cfg.py` |
| Legacy repo activation (one per process; cd into `scripts/`) and runner | `rxlab/legacy/` |
| Eval-override glue (`set_eval_params` of mdx_alan and deep-echo) | `rxlab/_nrx/eval_params.py` |

Weights load through a holder model with the legacy E2E layout, and loading
raises if no variable changes (the h5 by-name load skips mismatches silently).
Loading MDX's h5 changes 92 of 115 variables, as in the legacy run; the 23
others are worth a look before phase 3.

**Not done in phase 1:**

- Adapters for SST (`DUIDDPUSCHReceiver`, SST MDX with `h_ls`): `activate`
  raises `NotImplementedError` for `sst_*`. No SST weights or TFRecords to test
  against.
- `DeepEchoAdapter`, `HybridAdapter` and the unverified recipes (K-best, OAMP,
  MMNet, ARA/CNN/CHEA, deep-echo graph) are written but untested: no golden
  covers them.
- Training stays in the legacy scripts (design: the Trainer is built in
  PyTorch, Part 5); the adapters raise on `training=True`.
- `E2EModel(return_channel=True)` (NMSE) is left to the phase 2 Evaluator.
- The `.cfg` reader returns dicts; the typed `ExperimentCfg` schema is not
  written yet.

## Phase 2 status (2026-12-05)

Exit check met: on both ported studies the curves rxlab computes overlay the
Sionna 0.18 curves of the legacy studies (`rxlab compare`, figures in
`experiments/*/figs/`). See `experiments/README.md` for the commands.

| Piece | Where |
|---|---|
| ResultStore: Parquet shards, rows hold counts, BER/BLER computed on read, repeated points summed, `compact` | `rxlab/results/store.py` |
| Importer for legacy pickles (8/7/3-field lists, deep-echo metric dicts), TF-free unpickler; display name -> `receiver_key` | `rxlab/results/importers.py` |
| Point-by-point z-test between two sources | `rxlab/results/compare.py` |
| Experiment spec (OmegaConf, dotted overrides, unknown keys rejected) | `rxlab/eval/experiment.py` |
| MC loop with `sim_ber` semantics, results handed over per point | `rxlab/eval/sim_metrics.py` |
| Evaluator: task = (receiver entry, num_tx, MCS index), seeded per task, resume | `rxlab/eval/evaluator.py` |
| Figures from store queries; labels/colours in `styles.yaml` by `receiver_key` | `rxlab/plot/` |
| CLI `rxlab import / eval / show / compare / plot / compact` | `rxlab/cli.py` |
| Ported studies | `experiments/eval_4x2_tdla`, `experiments/eval_16x4_tdla` |

**Checks.**

- The Evaluator's own MC loop reproduces the goldens: running
  `baseline_lslin_lmmse` and `mdx` on the golden setup gives identical block-error
  counts at all 6 points, and bit errors differ by at most 2.
- `eval_4x2_tdla` (LS/lin, MDX, NRX × MCS 9/14/19, 2 UEs; reduced budget
  `max_mc_iter=300, num_target_block_errors=200, target_bler=1e-3`) against the
  legacy pickles: 119 matched points, max |z| 2.63 (LS/lin), 2.27 (MDX),
  3.41 (NRX, one point: MCS 19 at 5 dB, 0.184 vs 0.231). That is in line with
  119 tests whose z is overstated (UEs share a slot).
- `eval_16x4_tdla` (lslin, MDX, the three NRX models; 1 and 4 UEs; SNR step 1 dB from -11 dB, 300 iterations, 200 block errors, target BLER 1e-3): 192 matched points, max |z| 2.88 lslin, 3.18 MDX, 2.73 NRX. The two points above 3 are MDX with 4 UEs at BLER near 1e-2 (MCS 14 at -3 dB: 0.0079 vs 0.0058; MCS 19 at -1 dB: 0.0113 vs 0.0087); both are within the overstatement noted in `compare.py`, and the figure overlays in every panel.
- Imported curves alone redraw the legacy `bler_16x4_tdla.png` panel for
  panel.

**Decisions made in phase 2.**

- Results go under `experiments/<study>/results/` as Parquet shards, one per
  SNR point during a run. `rxlab compact` merges them before a commit.
- Rows imported from legacy pickles have `source = legacy-import` and no
  `config_hash`. Rows from runs have `source = rxlab`. Store keys include `mcs`
  as well as `mcs_arr_eval_idx`, because single-MCS models (16x4 NRX) all use
  index 0.
- The 0.18 legacy curves were imported with the stop rule they were run with.
  The new runs used a smaller budget given as CLI overrides. The YAML files
  record the original study settings, so a full rerun is `rxlab eval <exp>`.
  Its counts add to the stored ones.

**Not done in phase 2.**

- NMSE: the legacy `nmse_*` / latency pickles are a different format (the
  importer rejects them). `E2EModel(return_channel=True)` is still open.
- K-best receivers (`baseline_lmmse_kbest`, `baseline_perf_csi_kbest`) are in
  the YAML files with their legacy curves imported, but they were not rerun:
  their recipes are unverified, they are slow at 273 PRB, and LMMSE needs
  covariance matrices.
- `matplotlib` figures only. The palette validator from the dataviz guidance
  needs `node`, which is not installed. Colours are the legacy ones, and each
  receiver also has its own marker.

## Phase 3 status (2026-12-05)

Exit check met: with only the canonical copy of each component in use, all
21 golden points reproduce (`tests/golden/rxlab_phase3.csv`). See
`docs/phase3-selection.md` for the comparison and the choice.

| Piece | Where |
|---|---|
| Canonical TF code: copy of `legacy/mdx_alan/utils` (MDX, NRX, MultiStage, CHEA/ARA wrappers, baselines, Parameters) | `rxlab/_tf/` |
| Directories the copy reads (configs, weights, covariances; default `legacy/mdx_alan`) | `rxlab/_tf/paths.py` |
| SST `h_ls` input on MDX and NRX; adapters take `use_h_ls=True` (needs `h_ls`) | `rxlab/_tf/md_rx.py`, `neural_rx.py`, `rxlab/receivers/legacy_adapters.py` |
| `activate("rxlab")`: in-process, no `cd`, can run next to one legacy repo; MC loop is `rxlab.eval.sim_metrics` | `rxlab/legacy/__init__.py` |
| `repo: rxlab` (default) in experiment.yaml, replacing `legacy_repo` | `rxlab/eval/experiment.py` |
| Golden harness `--via canonical` | `tests/golden/record.py` |

**Decisions made in phase 3.**

- mdx_alan's code is canonical for every component it has. The deep-echo and
  SST copies are older or trimmed versions of it (MDX, MultiStage, baselines)
  or differ only in comments (NRX). The CHEA and ARA networks are the same
  code in deep-echo `blocks/` and mdx_alan.
- The copy is changed only for paths and `h_ls`. Fix bugs in both
  `rxlab/_tf` and `legacy/`; do not refactor (Part 5 replaces it).
- The canonical code hashes configs as `mdx_alan` (`config_repo`), so its runs
  combine with the phase 2 runs in the stores. Which code ran is in `git_sha`.
- The 23 MDX variables that the h5 load leaves unchanged are in the file with
  their initial values (BatchNorm moving stats never updated, the unused
  `input_norm3`, three `LMMSE_dummy` scalars set to 1): not a load bug.

**Not done in phase 3.**

- deep-echo graph receivers (`deep_echo`, `deep_echo_kbest`, `nrx_kbest`) and
  deep-echo's `Parameters` (generic CDL, NTN `OFDMDataset`) stay on
  `repo: deep_echo`: no weights or goldens. Their blocks move to PyTorch in
  Part 5.
- SST DUIDD and the Data Lake training loss (training is Part 5).

## Next step: Phase 4 (design doc, Part 4)

`DataLakeSource` plus the real-data evaluator on the canonical MDX (with
`use_h_ls=True`), so SST results enter the ResultStore. Exit check: reproduce
one SST paper table. It needs the SST weights and TFRecords / Data Lake
access, which are not on this machine (open question 2).

## Earlier plan: Phase 0 (design doc, Part 4)

1. Set up one environment (TF 2.15 + the patched Sionna 0.19.2) and confirm the
   three legacy code bases run under it. mdx_alan was developed on Sionna 0.18,
   so expect small fixes there.
2. Record golden results with fixed seeds, 3 SNR points each, into a
   ResultStore-shaped table under `tests/golden/`:
   `baseline_lslin_lmmse`, `baseline_lmmse_lmmse`, `baseline_multistage_lmmse`,
   `mdx` (mdx_alan weights), `nrx`, `deep_echo` (`chea16d`, `mdx_ntn`), and SST
   MDX on one TFRecord.
3. Then Phase 1: `Receiver` protocol, `RxInput`/`RxOutput`, adapters around the
   legacy receivers, `SimSource`, `E2EModel`, preset table for old `system`
   strings, legacy `.cfg` reader.
