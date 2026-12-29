# rxlab (Sionna 2.2 / PyTorch)

A framework for evaluating and training 5G NR PUSCH receivers, both classical
and neural, on simulated channels. It is a port of the TensorFlow rxlab
(Sionna 0.18/0.19) to [Sionna](https://github.com/NVlabs/sionna) 2.2.0 on
PyTorch. The receivers and configs are the same, and the TF weights load
without retraining.

- Receivers: LS / LMMSE / multistage channel estimation with LMMSE or K-best
  detection, learned estimators (ARA, CNN, comb-CNN, CHEA, DCT, transformer,
  CHNN-A), learned detectors (OAMP-Net2, MMNet), NRX, the model-driven
  receiver (MDX), the hybrid receiver and the MDX ablations.
- Evaluation: BER/BLER sweeps defined in `experiments/<study>/experiment.yaml`.
  The results are stored as Parquet, with plots and z-test comparisons against
  the stored TF curves.
- Training: `rxlab train <config> <system>` writes `.pt` checkpoints, which
  evaluation loads directly.

How the port was done, and how it was validated against the TF results:
[docs/sionna2-migration-plan.md](docs/sionna2-migration-plan.md).

## Install

Python 3.10–3.13.

```bash
pip install -e ".[dev]"        # sionna==2.2.0, torch, numpy; pytest from [dev]
python -m pytest -q tests      # optional check, CPU only
```

`pip` puts the `rxlab` command in your scripts directory (e.g.
`~/.local/bin`). If that directory is not on `PATH`, use `python -m rxlab.cli`
instead of `rxlab`; the arguments are the same.

### Conda environment (shared hosts)

On a host that others use too, install into a conda environment of your own.
pip then changes only that environment, not the system Python or other users'
environments.

```bash
conda create -p ~/envs/rxlab python=3.12
conda activate ~/envs/rxlab
python -m pip --version        # the path must be inside ~/envs/rxlab

export PYTHONNOUSERSITE=1      # ignore packages in ~/.local
python -m pip install --dry-run -e ".[dev]"    # preview, changes nothing
python -m pip install -e ".[dev]"
```

- Don't install into an environment that others use: `sionna==2.2.0` is pinned
  and would replace their version.
- Don't use `sudo pip` or `pip install --user`. If pip prints "Defaulting to
  user installation", it can't write to the environment: stop and check which
  one is active.
- Before training, look for a free GPU with `nvidia-smi` and select it, e.g.
  `CUDA_VISIBLE_DEVICES=1 rxlab train ...`.

To remove it: `conda deactivate`, then `conda env remove -p ~/envs/rxlab`.

### Weights

The TF weight files belong in `assets/weights/`. They are stored with Git LFS
and are **not committed yet**. To get them, copy them from the TF repo
(`legacy/mdx_alan/weights/`) into `assets/weights/`, or install git-lfs and
pull them once they are committed. Receivers without weights (all the
classical baselines) need nothing.

Optionally, convert a TF file to a PyTorch `state_dict` once. Evaluation
prefers the `.pt` file, and the TF file is no longer read after that:

```bash
rxlab weights convert mdx_res_blocks2_var_mcs_it1_ext.cfg mdx
rxlab weights convert cdl_16x8_mu.cfg baseline_lslin_oampnet --mcs-idx 1   # per-MCS files
```

| Flag | Meaning |
|---|---|
| `--mcs-idx N` | MCS array index, for weight file names that contain `{mcs}` |
| `--num-tx N` | number of users to build the receiver with |
| `--force` | overwrite an existing `.pt` file |

### Moving to another host

A clone has the code, configs and docs, but not the files that git doesn't
track. Copy these from the old host:

| Folder | Size | Needed for |
|---|---|---|
| `assets/weights/` | 39 MB | trained receivers, LMMSE covariances, some unit tests |
| `assets/data/` | 137 MB | training and evaluating the [geometry-aware estimator](#geometry-aware-estimator); `rxlab geo` can also regenerate it |
| `logs/train/geowm_4x2_pilot4000/` | 330 MB | weights of its 4,000-step pilot; optional |

```bash
# on the old host, in the repo
rsync -avR assets/weights assets/data logs/train/geowm_4x2_pilot4000 \
  user@newhost:/path/to/rxlab-sionna-2/
```

Then, on the new host:

```bash
cd /path/to/rxlab-sionna-2
pip install -e ".[dev]"        # shared host: use a conda environment, see above
python -c "import torch; print(torch.cuda.is_available())"   # True is needed for training
python -m pytest -q tests

# only to evaluate the geowm pilot: put its weights where rxlab eval looks
cp logs/train/geowm_4x2_pilot4000/geowm_4x2_geowm_weights.pt assets/weights/
```

To continue the work with Claude Code, open the repo folder on the new host and
start a new conversation; it doesn't know the earlier ones. Have it read the
relevant document first. For the geometry-aware estimator that is
[docs/geowm-estimator.md](docs/geowm-estimator.md), with the open work in
section 9.1.

## Layout

```
assets/config/*.cfg      system configs (antennas, PRBs, MCS, channel, training schedule)
assets/weights/          weights (TF originals and converted .pt) and covariance matrices
experiments/<study>/     experiment.yaml, results/*.parquet, figs/*.png
rxlab/_torch/            receivers, channel models, Parameters (the Sionna 2.2 port)
rxlab/train/             training (rxlab train)
rxlab/eval/              experiment spec, evaluator, Monte Carlo loop
rxlab/cli.py             the rxlab command
docs/                    design, workflow, migration plan
tests/                   unit tests and the BLER goldens (tests/golden)
```

## Evaluation

An evaluation is defined in an experiment folder. Its `experiment.yaml` lists
the receivers, each with its config, and the sweep:

```yaml
name: eval_4x2_tdla
eval:                                 # channel and system overrides for evaluation
  channel_type_eval: NTDLlow
  tdl_models: [A]
  max_ut_velocity_eval: 56.0
  n_size_bwp_eval: 273                # PRBs
  batch_size_eval: 30
mcs_index: [9, 14, 19]                # MCS by mcs_arr_eval_idx
receivers:                            # entry name = preset name (see Receivers)
  baseline_lslin_lmmse: {config: baselines_4x2.cfg}
  mdx:                  {config: mdx_res_blocks2_var_mcs_it1_ext.cfg}
  nrx:                  {config: nrx_large_var_mcs_64qam_masking.cfg}
sweep:
  num_tx: [2]
  mcs_arr_eval_idx: [0, 1, 2]
  snr_db: {start: -12, stop: 15, step: 1}
  stop: {max_mc_iter: 2000, num_target_block_errors: 500, target_bler: 1.0e-4}
seed: 42
figures:
  - {name: bler_4x2_tdla, metric: bler, facet: mcs_arr_eval_idx, num_tx: 2}
```

The two shipped studies are `experiments/eval_4x2_tdla` (4x2, 2 users) and
`experiments/eval_16x4_tdla` (16x4, 1–4 users). See
[experiments/README.md](experiments/README.md) for the full format.

### Commands

```bash
rxlab eval    experiments/eval_4x2_tdla --list                 # show the tasks, run nothing
rxlab eval    experiments/eval_4x2_tdla --gpus 0,1             # all receivers, one task per GPU
rxlab eval    experiments/eval_4x2_tdla --cpu 4                # 4 CPU workers, no GPU
rxlab eval    experiments/eval_4x2_tdla --receivers mdx,nrx    # some receivers only
rxlab show    experiments/eval_4x2_tdla                        # what is in the result store
rxlab plot    experiments/eval_4x2_tdla                        # figures -> figs/
rxlab import  experiments/eval_4x2_tdla                        # load the stored TF curves
rxlab compare experiments/eval_4x2_tdla                        # z-test: this port vs TF curves
rxlab compact experiments/eval_4x2_tdla                        # merge result shards (not during eval)
```

A task is one (receiver, num_tx, MCS index) combination. Each task runs in its
own worker process, and its log goes to `<study>/results/logs/`. Every
finished SNR point is written immediately. A rerun skips the stored points
and adds to them, so you can raise the budget later and refine the curves.

`rxlab eval` options:

| Flag | Meaning |
|---|---|
| `--receivers a,b` | only these receiver entries (default: all) |
| `--tasks key:ntx:mcs,...` | exact tasks, e.g. `mdx:2:1,nrx:2:0` |
| `--gpus 0,1` | GPUs to use, one task per GPU at a time (default: `CUDA_VISIBLE_DEVICES`, else `0`) |
| `--cpu N` | run on the CPU with N parallel workers; each gets `cores / N` threads |
| `--no-resume` | rerun points that are already stored |
| `--list` | print the tasks and exit |

`rxlab compare` options: `--a rxlab --b legacy-import` (the sources to
compare), `--z 3` (the threshold), `--strict` (exit 1 if any |z| exceeds the
threshold).

### Overrides

Any key of `experiment.yaml` can be overridden on the command line as a dotted
`key=value`. A misspelt key is an error, never silently ignored:

```bash
# small, quick run: fewer Monte Carlo iterations, a few SNR points, one MCS
rxlab eval experiments/eval_4x2_tdla --cpu 2 --receivers baseline_lslin_lmmse \
    sweep.stop.max_mc_iter=50 sweep.snr_db.start=0 sweep.snr_db.stop=6 \
    sweep.mcs_arr_eval_idx=[1]

# per receiver: a different SNR range for MDX, a smaller grid for everything
rxlab eval experiments/eval_4x2_tdla receivers.mdx.sweep.snr_db.stop=8 eval.n_size_bwp_eval=52
```

Keys under `eval:`, at the top level or per receiver:

| Key | Meaning |
|---|---|
| `channel_type_eval` | `NTDLlow`, `DoubleTDLlow` / `DoubleTDLmedium` / `DoubleTDLhigh`, `RT` (ray-traced site), `TDL-B100`, `TDL-C300`, `CDL-A`..`CDL-E`, `UMi`, `UMa`, `AWGN` |
| `tdl_models` | e.g. `[A]`, `[A, B, C]` |
| `max_ut_velocity_eval` | UE speed, m/s |
| `n_size_bwp_eval` | number of PRBs |
| `batch_size_eval`, `batch_size_eval_small` | Monte Carlo batch sizes (large and small recipes) |
| `cdl_models_eval`, `cdl_delay_spread_eval`, `cdl_angle_scale_eval`, `cdl_aoa_offsets_eval` | CDL channel settings |
| `noise_var_est`, `noise_var_est_scale`, `noise_var_est_chest`, `err_var_cal`, `llr_scale` | noise and error-variance estimation, LLR scaling |
| `multistage_freq_window`, `multistage_order`, `multistage_freq_only`, `multistage_centre_cov` | multistage estimator |
| `dct_nprb`, `dct_num_keep`, `dct_max_delay`, `dct_domain`, `dct_interp`, `dct_threshold` | DCT estimator |
| `ara_prb_partition`, `chea_prb_partition`, `chea_prb_window` | PRB partitioning of ARA / CHEA |
| `ablation_combo`, `ablation_front_end` | MDX ablation (below) |
| `cov_label`, `initial_chest` | covariance file label, initial channel estimate |
| `geo_config_eval`, `geowm_csi_input` | geo config of the BS, `ls` or `wiener` input (geometry-aware estimator) |

## Receivers

A receiver entry's name, or its `preset:` key, selects the receiver. Most
preset names follow `baseline_<estimator>_<detector>`:

| Estimator | Name part | Weights |
|---|---|---|
| Perfect CSI | `perf_csi` | – |
| LS, nearest neighbour / linear | `lsnn`, `lslin` | – |
| LMMSE | `lmmse` | needs covariance matrices (`rxlab cov`) |
| Multistage | `multistage` | – |
| Genie data-aided | `genie_da` | – |
| DCT denoiser | `dct` | – |
| ARA | `ara` | yes |
| CNN, CNN without FFT | `cnn`, `cnn_nofft` | yes |
| Comb-CNN | `combcnn` | yes |
| CHEA, CHEA-XL | `chea`, `cheaxl` | yes |
| Transformer | `tfm` | yes |
| CHNN-A | `chnna` | yes |
| Geometry-aware world model | `geowm` | yes, and a geo config ([below](#geometry-aware-estimator)) |

| Detector | Name part | Weights |
|---|---|---|
| LMMSE | `lmmse` | – |
| K-best | `kbest` | – |
| OAMP-Net2 | `oampnet` | yes (per MCS) |
| MMNet | `mmnet` | yes (per MCS) |

The presets that exist:

```
baseline_perf_csi_{lmmse,kbest,oampnet}     baseline_lslin_{lmmse,kbest,oampnet,mmnet}
baseline_lsnn_lmmse                         baseline_lmmse_{lmmse,kbest}
baseline_multistage_{lmmse,kbest,oampnet}   baseline_genie_da_lmmse
baseline_dct_{lmmse,kbest}                  baseline_ara_{lmmse,kbest,oampnet}
baseline_cnn_{lmmse,kbest,oampnet}          baseline_cnn_nofft_{lmmse,kbest}
baseline_combcnn_{lmmse,kbest}              baseline_chea_{lmmse,kbest}
baseline_cheaxl_{lmmse,kbest}               baseline_tfm_{lmmse,kbest}
baseline_chnna_lmmse                        baseline_geowm_{lmmse,kbest}
```

Neural receivers:

| Preset | Receiver | Trainable with `rxlab train` |
|---|---|---|
| `nrx` | NVIDIA neural receiver | `nrx` |
| `mdx` | model-driven receiver (CHNN + LMMSE + demapper per iteration) | `mdx` |
| `mdx_ablation` | MDX with parts replaced by classical blocks, or another front end | `mdx_ablation` (combination `mdx` only) |
| `hybrid_a`, `hybrid_b` | hybrid receiver, path A / path B | `hybrid` |

The `deep_echo*`, `*_duidd` and `nrx_kbest` presets are in the preset table
only for the stored TF result labels. They are not available in this port.

An entry can use a different result key, so that several configs give one
curve. For example, single-MCS NRX models:

```yaml
receivers:
  nrx_mcs9:  {key: nrx, preset: nrx, config: nrx_large_16x4_4qam.cfg,  mcs_index: [9]}
  nrx_mcs19: {key: nrx, preset: nrx, config: nrx_large_16x4_64qam.cfg, mcs_index: [19]}
```

### MDX ablation

`mdx_ablation` takes the trained MDX and swaps parts of each iteration
(CHNN, LMMSE, demapper) for classical blocks, or replaces its front end:

| `ablation_combo` | CHNN | LMMSE | Demapper |
|---|---|---|---|
| `base` | LS nn | classical | classical |
| `1` | MDX | classical | classical |
| `2` | LS nn | MDX | classical |
| `3` | LS nn | classical | MDX |
| `4` | LS nn | MDX | MDX |
| `5` | MDX | MDX | classical |
| `mdx` | MDX | MDX | MDX (= `mdx`) |

`ablation_front_end`: `lsnn` (default), `cnn`, `cnn_nofft` or `ara`. ARA
loads the weights named by `ara_front_end_weights` in the config.

```yaml
receivers:
  abl_base: {preset: mdx_ablation, config: mdx_res_blocks2_var_mcs_it1_ext.cfg,
             eval: {ablation_combo: base}}
  abl_2:    {preset: mdx_ablation, config: mdx_res_blocks2_var_mcs_it1_ext.cfg,
             eval: {ablation_combo: "2"}}
```

### Covariance matrices

`baseline_lmmse_*` needs spatial, time and frequency covariance matrices for
its config. `assets/weights/` has them for `baselines_4x2`. To make others:

```bash
rxlab cov baselines_4x2.cfg --n-prb 132 --num-samples 20000
rxlab cov cdl_16x8_mu.cfg --channel CDL-C --out-label cdl_16x8_mu_cdlc
```

Flags: `--n-prb`, `--num-samples`, `--batch-size`, `--channel` (`UMi`
default, or `CDL-A`..`CDL-E`), `--delay-spread`, `--angle-scale`,
`--aoa-offset`, `--max-ut-velocity`, `--out-label`, `--seed`.

## Training

```bash
rxlab train <config.cfg> <nrx|mdx|mdx_ablation|hybrid> [options]
```

```bash
# NRX from its config's schedule, on a GPU
rxlab train nrx_large_var_mcs_64qam_masking.cfg nrx --device cuda --seed 1

# MDX fine-tune: transfers transfer_weights_path from the config first
rxlab train cdl_16x8_mu_mdxtrain.cfg mdx --device cuda:1

# hybrid receiver, short CPU run into a scratch folder
rxlab train hybrid_16x8_mu.cfg hybrid --iters 3000 --batch-size 16 \
    --save-every 500 --log-every 100 --out-dir /tmp/w

# MDX with the ARA front end (needs ara_front_end_weights from the config)
rxlab train cdl_16x8_mu_aramdx_it1.cfg mdx_ablation --device cuda
```

| Flag | Meaning |
|---|---|
| `--device` | `cpu` (default), `cuda`, `cuda:1`, ... |
| `--seed N` | random seed (default: random, and printed) |
| `--out-dir DIR` | where `<label>_weights.pt` is written and resumed from (default `assets/weights`) |
| `--logdir DIR` | training logs (default `logs/train`): `log.csv`, `config.txt`, TensorBoard if installed |
| `--iters N` | override `num_iter` of every schedule stage |
| `--batch-size N` | override the batch size of every stage |
| `--save-every N` | override `num_iter_train_save` (checkpoint interval) |
| `--log-every N` | override `num_iter_step` (log and eval interval); `--save-every` must be a multiple of it |

The run goes through these steps:

1. It builds the receiver from the config, with `system` set to the training
   system.
2. If the config sets `transfer_weights_path` and the file exists, it
   transfers those weights. A `.pt` file transfers every tensor whose name and
   shape match, e.g. a 1-iteration MDX into a 2-iteration one. A TF file must
   fit the receiver exactly; otherwise convert it first. If there is nothing
   to transfer, it resumes from `<out-dir>/<label>_weights.pt` when that file
   exists.
3. With `copy_stage0_to_new_stages = True`, MDX iterations 2..N start as
   copies of iteration 1. `lr_mul` scales the gradients of the transferred
   tensors.
4. It trains by the config's `training_schedule`, saving every
   `num_iter_train_save` iterations. If the weights become NaN, it reloads the
   last save.

Training settings come from the `.cfg` file:

```python
label = 'hybrid_16x8_mu'                  # weights: <label>_weights.pt
training_schedule = {
    "num_iter": [3000],                   # one entry per stage
    "learning_rate": [3e-5],
    "batch_size": [16],
    "train_tx": [False],                  # True is not supported in this port
    "min_training_snr_db": [[0., 1., ...]],   # per number of users
    "max_training_snr_db": [[12., 13., ...]],
    "double_readout": [True],             # extra channel-MSE loss
    "apply_multiloss": [False],
    "weighting_double_readout": [[.01, .01]],
    "cgnn_steps": [-1]}
num_iter_train_save = 200
num_iter_step = 200
transfer_weights_path = '../weights/mdx_res_blocks2_var_mcs_it1_ext_weights.h5'   # optional
lr_mul = [0.001, 1, 1, 1, 1]              # optional, with a transfer
```

Environment variables: `MDX_GRAD_CLIP=<norm>` clips the gradient norm, and
`MDX_SNAPSHOT_EVERY=<n>` also writes a snapshot every n iterations.

To evaluate a trained receiver, use its config in an `experiment.yaml`. The
`.pt` checkpoint is picked up from `assets/weights` by its label. If you
trained into `--out-dir`, copy the file there first.

## Geometry-aware estimator

`baseline_geowm_*` estimates the channel from the DMRS (LS or Wiener) and the
point cloud of the buildings and obstacles around the BS. The two token
sequences go through a 24-stage local/global transformer and a
mixture-of-experts head, after EMWM (arXiv:2608.17769); details and shapes are
in [geo_wm_estimator.py](rxlab/_torch/geo_wm_estimator.py). The UE position is
not used.

The cloud comes from a **geo config**, `assets/config/geo/<name>.yaml`. Each
point is relative to the BS: x along the array boresight, y to its left, height
measured from the antenna (negative below it), then conductivity [S/m] and
relative permittivity:

```yaml
name: my_site
columns: [x, y, height, conductivity, permittivity]
points:
- [35.2, -12.0, -4.5, 0.011, 7.07]
```

A statistical channel (TDL, CDL, UMi) has no relation to any cloud, so training
and evaluation use `channel_type = 'RT'`: `rxlab geo` places BS sites in a
Sionna RT scene and writes the geo config together with the matching paths
(`assets/data/rt/`, not committed). The sites of `geowm_4x2.cfg`:

```bash
rxlab geo munich   --num-sites 9  --num-ue 2000 --seed 1             # training
rxlab geo munich   --num-sites 3  --num-ue 2000 --seed 11 --start 9
rxlab geo florence --num-sites 12 --num-ue 2000 --seed 2
rxlab geo etoile   --num-sites 4  --num-ue 2000 --seed 3             # validation, test

rxlab train geowm_4x2.cfg geowm            # --resume continues an interrupted run
rxlab eval  experiments/eval_geowm_4x2
```

Design, results so far and test procedure:
[docs/geowm-estimator.md](docs/geowm-estimator.md).

`geowm_4x2_grid.cfg` is a variant with one token per CSI entry and an additional
518 x 518 height grid of each site, cut into 14 x 14 patches. It uses only the
geometry in front of the BS array. Generate it first:

```bash
for f in assets/config/geo/*.yaml; do rxlab geo $f --grid 518; done
rxlab train geowm_4x2_grid.cfg geowm
```

Settings are in the `[geometry]` and `[geowm]` sections of the config. During
training, `logs/train/<label>_geowm/val.csv` lists the NMSE on the validation
sites for the classical estimate (`base`) and for the network with the right
cloud (`net`), without one (`no_cloud`) and with another site's (`wrong_cloud`).
The geometry helps only if `net` is better than the last two.

## Tests

```bash
python -m pytest -q tests                       # unit tests, CPU, a few seconds
python tests/golden/compare.py --only-matched   # BLER goldens of this port vs the TF goldens
```

## License

See [LICENSE.txt](LICENSE.txt). Files derived from NVIDIA code keep their
NVIDIA license headers.
