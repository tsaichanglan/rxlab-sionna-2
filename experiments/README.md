# Experiments

One folder per study, replacing the legacy `eval_*/` folders (design 3.2, 3.8).

```
experiments/<study>/
├── experiment.yaml     # receivers × sweep, legacy imports, figures
├── results/*.parquet   # ResultStore shards (one row per grid point, counts)
└── figs/*.png          # rxlab plot output
```

| Study | Port of | What |
|---|---|---|
| `eval_4x2_tdla` | `legacy/mdx_alan/eval_4x2_tdla` | 4x2, 2 UEs, TDL-A 56 m/s, 273 PRB, MCS 9/14/19 |
| `eval_16x4_tdla` | `legacy/mdx_alan/eval_16x4_tdla` | 16x4, 1–4 UEs, TDL-A 34 m/s, 273 PRB, MCS 9/14/19 |

## Commands

```bash
conda activate rxlab
rxlab import  experiments/eval_4x2_tdla      # legacy pickles -> rows with source=legacy-import
rxlab eval    experiments/eval_4x2_tdla --gpus 0,1 [--receivers mdx,nrx] [key=value ...]
rxlab show    experiments/eval_4x2_tdla      # what is in the store
rxlab compare experiments/eval_4x2_tdla      # rxlab vs legacy-import, z-test per point
rxlab plot    experiments/eval_4x2_tdla      # figures: in experiment.yaml -> figs/
rxlab compact experiments/eval_4x2_tdla      # merge shards before committing
```

(`python -m rxlab.cli ...` works without installing the entry point.)

- **eval** runs one worker process per task, a task being (receiver entry,
  num_tx, MCS index), one task per GPU at a time. Logs go to `results/logs/`
  (not in git). Each finished SNR point is written immediately, so an
  interrupted run can be restarted and skips stored points. Every task is
  seeded with `seed:` before it builds anything; with the golden setup the
  Evaluator reproduces `tests/golden/goldens.csv` count for count.
- **Overrides** are OmegaConf dotted keys and apply to the whole spec, e.g.
  `sweep.stop.max_mc_iter=300 receivers.mdx.sweep.snr_db.start=-4`. Unknown
  keys are an error.
- **Rows hold counts.** Points run more than once (a resumed run, or a
  second run with a larger budget) are summed when the store is read, so
  adding budget later refines the existing estimate.
- **Labels and colours** come from `rxlab/plot/styles.yaml`, keyed by
  `receiver_key`. Imported legacy curves are drawn dotted with open markers.

## Receivers

Receivers are legacy `system` strings through presets
(`rxlab/config/presets.py`) and the phase 1 adapters. `repo:` names the code
they are built from: `rxlab` (the default) is the canonical copy in
`rxlab/_tf` (phase 3), which can run in the same process as anything else.
A legacy repo (`mdx_alan`, `deep_echo`) can be named instead, to rerun the
reference code; only one of those can be loaded per process. Configs and
weights still come from `legacy/mdx_alan`. An entry's `preset` defaults to its
name, and its `key` (the `receiver_key` rows are stored under) defaults to its
name too. Several entries can share a key, as the three single-MCS NRX models
of `eval_16x4_tdla` do.

The K-best receivers are listed (their legacy curves are imported) but their
eval recipes are not verified against a golden. `baseline_lmmse_kbest` also
needs the covariance matrices of its config (`compute_cov_mat.py`).
