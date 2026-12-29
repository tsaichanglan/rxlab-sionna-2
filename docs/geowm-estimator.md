# Geometry-aware channel estimator (`geowm`): design, implementation, tests

State as of 2026-12-27. The estimator is implemented and tested, and a
4,000-step pilot has been trained. The full training has not been run, and
nothing is committed yet.

**Where it stands**

- The pilot beats LS + linear and LMMSE in channel NMSE at every SNR tested, on
  BS sites it was not trained on (section 7).
- In **BLER** it is better than LS + linear at low and medium SNR, but only
  equal to LMMSE.
- The point cloud does **not** help so far: another site's cloud gives the same
  NMSE as the right one. The gain comes from the DMRS alone.

## 1. Goal and sources

Estimate the full PUSCH channel grid from two inputs: the DMRS channel estimate
(LS or Wiener) and a point cloud of the buildings and obstacles around the base
station (BS).

| Paper | Used for |
|---|---|
| EMWM, arXiv:2608.17769v1 | architecture: Fig. 3 (tokens, 24-stage backbone), Fig. 4 (mixture-of-experts head), Eq. (28) (loss) |
| ChannelFM-GT, arXiv:2612.12853v1 | point cloud, Eqs. (3)-(4); N_pc = 4096 |
| ChannelLM, arXiv:2604.18021v1 | background: environment features combined with a few pilots |

Requirements set by the user:

- The UE position is not known to the receiver.
- A point is (x, y, height, conductivity, permittivity), relative to the BS.
- The cloud is read from a config file.
- The backbone has 24 stages.

## 2. Architecture

```mermaid
flowchart LR
  Y[received grid y] --> LS[LS at DMRS<br/>or Wiener]
  LS -->|"[B', A, 4, 14, 48]"| CT[CSI tokenization]
  G[geo config<br/>.yaml] -->|"[4096, 5]"| GT[geo tokenization]
  CT -->|336 tokens| U[concatenate<br/>592 tokens]
  GT -->|256 tokens| U
  U --> BB[backbone: 24 x<br/>local + global block]
  BB -->|CSI tokens, 768 wide| H[CSI head<br/>3 MoE branches]
  LS --> H
  H -->|correction| P((+))
  LS -->|classical estimate| P
  P --> O[h_hat, err_var]
```

### 2.1 Dimensions

Reference case: `geowm_4x2.cfg`, 4 BS antennas, 2 users, 4 PRB. Each user is a
separate sample.

| Symbol | Meaning | Value |
|---|---|---|
| B, T, B' | slots, users, B' = B x T | B' = 16 in training |
| A | BS antennas | 4 |
| S x F | OFDM symbols x subcarriers per window | 14 x 48 |
| N_pc | points in the cloud | 4096 |
| d | token width | 384 (6 heads) |

### 2.2 Inputs

| Input | Shape | Content |
|---|---|---|
| CSI | `[B', A, 4, S, F]` | Re, Im, pilot mask, log10 error variance |
| Point cloud | `[N_pc, 5]` | x, y, height [m], conductivity [S/m], relative permittivity |

- `geowm_csi_input = 'ls'` (default): LS estimates at the DMRS (symbols 2 and
  11, every second subcarrier), zeros elsewhere.
- `geowm_csi_input = 'wiener'`: the LMMSE-interpolated grid. It needs the
  covariance matrices of `cov_label`. Its shapes and untrained output are
  tested, but no network has been trained on it.
- The CSI is divided by its RMS per user; the output is scaled back.
- One cloud describes one BS and is shared by all users in the batch.

### 2.3 Modules

All in `rxlab/_torch/geo_wm_estimator.py`.

| Module | Operation | Output |
|---|---|---|
| `GeoWMNet.tokenize_csi` | linear projection of 2-symbol x 4-subcarrier patches (one DMRS cover-code pair) + grid, antenna and type embeddings | `[B', 4 x 84, 384]` |
| `GeoTokenizer` | 256 farthest-point centres with 32 neighbours each; MLP 5-64-128-384 and max-pooling; plus an embedding of the centre position | `[256, 384]` |
| `WorldModelBackbone` | 24 stages of (local block, global block); returns [local ; global] of the last stage | `[B', 592, 768]` |
| `CSIHead` | un-patch, two 3x3 convolutions, then three mixture-of-experts branches (input CSI, tokens, fusion) with 5 experts each | `[B', A, 3, 14, 48]` |

- **Block:** LayerNorm, attention, add; LayerNorm, feed-forward, add.
- **Local attention** works within each antenna (84 tokens) and within the
  geometry (256 tokens). **Global attention** covers all 592 tokens.
- Rotary embedding encodes symbol and subcarrier position; geometry tokens
  carry their position in the centre embedding instead.
- Size: 86.3 M parameters, of which 85.2 M are in the backbone.

### 2.4 Variant with a height grid (`geowm_4x2_grid.cfg`)

Sections 2.1 to 2.3 describe `geowm_4x2.cfg`, the configuration of the pilot.
This variant follows the EMWM tokenization more closely. Its 4,000-step
run was stopped near step 1,700 (`logs/train/geowm_4x2_grid_4000`, checkpoint at
step 1,000), so there is no final result yet.

| Input | Tokenization | Tokens |
|---|---|---|
| CSI | one linear projection per antenna, symbol and subcarrier entry (EMWM Eq. (12)), no patches | 4 x 14 x 48 = 2688 |
| Height grid `[518 x 518, 5]` | 14 x 14 patches, linear projection of height, conductivity and permittivity, plus an embedding of the patch centre (EMWM Eqs. (9)-(10), as for its camera images) | 37 x 37 = 1369 |
| Point cloud `[4096, 5]`, UE sector only | `GeoTokenizer`, unchanged | 256 |
| **Total** | | **4313** |

- Only the geometry in front of the array is used: UEs are within 60 degrees of
  the boresight, and the BS element pattern suppresses what is behind.
- The grid is the topmost surface every 0.77 m in a 400 x 400 m square, ground
  included: x (boresight) from 0 to 400 m, y from -200 to 200 m. One patch covers
  10.8 x 10.8 m.
- The grid contains no walls, so a point cloud stays as an input: 4096 surface
  points within 200 m and 60 degrees of the boresight. It is stored with the grid;
  the all-around cloud of the geo config is not used.
- Grid patches and cloud groups share one position embedding (metres from the
  BS) and form one group for local attention.
- `geo_dropout` and `no_cloud` remove both; `wrong_cloud` swaps both.
- `grad_checkpoint` is on: without it, 8 slots per step do not fit in 48 GB.
- On an RTX 6000 Ada a step takes about 1.6 s with 6 GB peak memory, against 0.13 s
  and 9 GB for `geowm_4x2.cfg`: about 44 hours for 100,000 steps.
- Set `OMP_NUM_THREADS=4` on shared hosts: with many CPU threads in contention the
  start-up took more than 10 minutes.
- Pilot weights do not fit this network. It has its own label, so the two sets
  of weights do not overwrite each other.

Options in `geowm_net`: `patch` (CSI, default `(1, 1)`), `grid_size` (absent: no
grid), `grid_patch`, `grad_checkpoint`.

### 2.5 Outputs

| Output | Shape | How |
|---|---|---|
| `h_hat` | `[B, 1, A, T, 1, S, F]` complex | classical estimate + correction |
| `err_var` | same, real | classical error variance x exp(third head channel) |

The last layer starts at zero, so **an untrained network returns exactly the
classical estimate**. The estimator replaces `PUSCHLSChannelEstimator`, so every
detector works with it. Bands wider than 4 PRB are processed in 4-PRB windows;
if the band is not a multiple, the last window overlaps the previous one.

### 2.6 Differences from EMWM

| EMWM | Here | Reason |
|---|---|---|
| camera images | point cloud, and optionally a height grid | requirement |
| depth head | none | not needed |
| backbone pretrained as HunyuanWorld-Mirror (Tencent's 3D world model, arXiv:2510.10726), fine-tuned with LoRA | trained from scratch | image weights are unlikely to suit these tokens |
| d = 1024 | d = 384 | about 6 times cheaper per training step (measured) |
| one token per CSI entry | the same in `geowm_4x2_grid.cfg`; 2 x 4 patches in `geowm_4x2.cfg` | 336 CSI tokens instead of 2688 |
| direct prediction | correction to the classical estimate | starts at the baseline |
| antenna x subcarrier | plus OFDM symbols, pilot mask, error variance | PUSCH slot and detector need them |

EMWM does not say how tokens are grouped for local attention. Grouping by
antenna is our interpretation.

## 3. Geo config

`assets/config/geo/<name>.yaml`, read and checked by `rxlab/config/geo.py`:

```yaml
name: my_site
columns: [x, y, height, conductivity, permittivity]
site: {...}          # optional: only for ray tracing, never read by the receiver
points:
- [35.2, -12.0, -4.5, 0.011, 7.07]
```

The BS antenna is the origin, x points along the array boresight and y to its
left. Height is measured from the antenna, so points below it are negative. The
reader rejects wrong columns, NaN, negative conductivity and permittivity
below 1.

| Option in `geowm_4x2.cfg` | Meaning |
|---|---|
| `geo_config` | training sites (list) |
| `geo_config_eval_sites` | validation sites; must not overlap the training sites |
| `geo_config_eval` | the one site a receiver serves in `rxlab eval` |

## 4. Training data

TDL, CDL and UMi channels are statistical and unrelated to any point cloud.
Training therefore uses `channel_type = 'RT'`: `rxlab geo` places BS sites in a
Sionna RT scene and takes the cloud and the propagation paths from that scene.

- **Site:** outdoor mast of 10-25 m with random boresight. The cloud is sampled
  uniformly from building surfaces within 200 m; the ground is left out.
- **Paths:** 2000 outdoor UEs per site in a 120 degree sector, up to 4
  interactions with diffraction, 32 strongest paths kept, 2.14 GHz.
- **At run time** (`rxlab/_torch/rt_channel.py`): one site per batch, random
  UEs, random speed with Doppler per path, unit average link power.
- **Split:** 12 Munich and 12 Florence sites for training, 4 Etoile sites for
  validation and test.

UE positions are used only for tracing and are not stored.

## 5. Training

`rxlab/train/geowm.py`, settings in `geowm_training`:

- **Target:** the effective channel after precoding, which is what the DMRS see.
- **Loss:** amplitude + power-weighted phase + NMSE, plus 0.01 x a Gaussian
  likelihood that trains `err_var` only.
- **Normalization:** errors are divided by (channel power + classical error
  variance) per user. Dividing by the power alone failed: precoding cancels some
  links almost completely, and those links dominated the loss (about 300).
- **Optimizer:** AdamW, learning rate 2e-4 with warm-up and cosine decay,
  gradient clipping at 1, bfloat16 on the GPU.
- **SNR:** uniform in -5 to 25 dB, Es/N0. `rxlab eval` uses Eb/N0 instead, since
  the config sets `ebno = True`.
- **Geometry dropout:** 10% of the iterations run without a cloud.

## 6. Implementation

| File | Content |
|---|---|
| `rxlab/_torch/geo_wm_estimator.py` | network and estimator |
| `rxlab/config/geo.py` | geo config reader and writer |
| `rxlab/data/rt.py` | site generation and ray tracing (`rxlab geo`) |
| `rxlab/_torch/rt_channel.py` | channel from the stored paths |
| `rxlab/train/geowm.py` | trainer and validation |
| `assets/config/geowm_4x2.cfg` | configuration |
| `experiments/eval_geowm_4x2/` | BLER study |
| `tests/test_geowm.py` | unit tests |

Changed: `baseline_rx.py` and `presets.py` (`baseline_geowm_lmmse`,
`baseline_geowm_kbest`), `parameters.py` (`RT` channel), `eval_params.py`,
`cli.py`, `README.md`, `.gitignore`.

Problems found and fixed on the way:

| Problem | Fix |
|---|---|
| Validation reported +1.4 dB NMSE for LS at 20 dB: the shared estimator used the training task's random DMRS | each task has its own estimator and shares only the network; regression test added |
| Cancelled links dominated the loss | normalization of section 5; regression test added |
| Tracing was slow: Dr.Jit recompiled whenever the number of UEs changed | fixed set of receivers that only move; blocked sites are given up early |
| `baseline_lmmse_lmmse` crashed when the covariance covered more PRBs than the grid (existing bug) | covariance is cut to the grid |

## 7. Results of the pilot

4,000 steps of 8 slots, about 50 minutes on the GB10 GPU.

### 7.1 Channel NMSE [dB], four Etoile sites (not used in training)

60 batches of 8 slots per SNR. LMMSE uses the UMi covariance of `baselines_4x2`,
not one matched to these sites, so a matched LMMSE would be a stronger baseline.

| Es/N0 [dB] | LS + linear | LMMSE | geowm, right cloud | geowm, no cloud | geowm, wrong cloud |
|---|---|---|---|---|---|
| -5 | -1.22 | -9.00 | **-13.07** | -13.01 | -13.09 |
| 0 | -6.44 | -12.62 | **-17.06** | -16.97 | -17.05 |
| 5 | -11.49 | -16.24 | **-20.22** | -20.14 | -20.19 |
| 10 | -16.29 | -19.82 | **-23.37** | -23.30 | -23.32 |
| 15 | -20.21 | -23.13 | **-25.89** | -25.82 | -25.83 |
| 20 | -24.37 | -27.24 | **-27.85** | -27.73 | -27.79 |

- The network is 0.6 to 4.4 dB better than LMMSE.
- Right and wrong cloud differ by at most 0.06 dB, so the network does not use
  the geometry. Removing the cloud costs about 0.1 dB, but any cloud recovers it.

Possible reasons, not yet tested: without the UE position the cloud describes
only the BS surroundings; 24 training clouds are few; 4 PRB (1.44 MHz) resolve
little delay structure; 4,000 steps are short.

### 7.2 BLER, site `etoile_00`, MCS 14, 2 users

LMMSE detection in all rows; blocks per point: 660 to 5,580.

| Eb/N0 [dB] | LS + linear | LMMSE | geowm (pilot) | Perfect CSI |
|---|---|---|---|---|
| 0 | 0.809 | 0.742 | 0.726 | 0.696 |
| 4 | 0.552 | 0.486 | 0.480 | 0.450 |
| 8 | 0.383 | 0.335 | 0.325 | 0.289 |
| 12 | 0.219 | 0.189 | 0.193 | 0.160 |
| 16 | 0.128 | 0.111 | 0.120 | 0.091 |

- geowm is better than LS + linear up to 12 dB; at 16 dB the difference is
  within the statistical error.
- geowm and LMMSE are equal within the statistical error at every point: **the
  NMSE gain does not carry over to BLER.**
- A possible reason, not yet tested: block errors come mostly from weak links,
  while the NMSE of 7.1 is dominated by strong ones and the loss gives weak
  links little weight. The predicted `err_var` has not been checked either.

## 8. Test procedure

### 8.1 Unit tests (CPU, about 1 minute)

```bash
pip install -e ".[dev]"
python -m pytest -q tests                  # expected: 75 passed
python -m pytest -q tests/test_geowm.py    # the 25 tests of this estimator
```

| Area | What is checked |
|---|---|
| Geo config | write/read round trip; seven kinds of bad files are rejected; BS frame orientation |
| Network | 24 stages, 336 + 256 tokens; shapes; a token holds exactly its patch |
| Geometry | output depends on the cloud but not on the order of its points |
| Physics | LS at the DMRS equals the precoded channel at 60 dB |
| Start point | untrained output equals LS + linear, or Wiener |
| Bands | windows cover 22 PRB, which is not a multiple of 4 |
| Training | loss falls; gradients reach the geometry tokenizer; faded links stay bounded; validation uses its own pilots |
| Receiver | decodes a slot; refuses more than one site; presets exist |

The tests use small networks and synthetic paths, so they need no ray tracer,
GPU or weights, except the covariance files in `assets/weights/` for the Wiener
case.

### 8.2 Data

```bash
rxlab geo munich   --num-sites 9  --num-ue 2000 --seed 1
rxlab geo munich   --num-sites 3  --num-ue 2000 --seed 11 --start 9
rxlab geo florence --num-sites 12 --num-ue 2000 --seed 2
rxlab geo etoile   --num-sites 4  --num-ue 2000 --seed 3
```

Expected: 28 geo configs (5 MB) and 28 path files (137 MB, git-ignored). To
trace paths for an existing geo config with a `site:` block:
`rxlab geo assets/config/geo/<name>.yaml`.

Height grids and sector clouds for `geowm_4x2_grid.cfg` (git-ignored, `assets/data/geo/`):

```bash
for f in assets/config/geo/*.yaml; do rxlab geo $f --grid 518; done
```

Alignment check, done by hand for three Munich sites: 74-77% of the cloud points
fall over a building, against 47-56% for a mirrored cloud. The rest are wall
points on building edges.

### 8.3 Training

```bash
rxlab train geowm_4x2.cfg geowm --iters 4000 --val-every 1000 --out-dir /tmp/geowm --logdir /tmp/geowm/log
rxlab train geowm_4x2.cfg geowm            # full run, 100,000 steps
rxlab train geowm_4x2.cfg geowm --resume   # continue the full run
```

At the measured 0.75 s per step, the full run takes about 21 hours. In
`val.csv`, check that:

1. `base` falls steadily with SNR (about -24 dB at 20 dB). If not, the data is wrong.
2. `net` is below `base` at every SNR.
3. `net` is clearly below `wrong_cloud`. Only then does the geometry help.

### 8.4 BLER

```bash
rxlab eval experiments/eval_geowm_4x2
rxlab plot experiments/eval_geowm_4x2
```

This needs `assets/weights/geowm_4x2_geowm_weights.pt`, which the full training
writes. The pilot weights are in `logs/train/geowm_4x2_pilot4000/`
(git-ignored); copy them there to evaluate the pilot.

## 9. Limits and next steps

- **Not real time:** the backbone alone takes about 16 ms per user and 4-PRB
  window; a slot is 0.5 ms.
- **One configuration tested:** 4 antennas, 2 users, 4 PRB, 2.14 GHz.
- **Missing comparison:** the existing transformer estimator (`tfm`) has no
  weights for this setup.

### 9.1 Open investigations

Noted on 2026-12-27; neither has been started. Do both before the 21-hour run.

**A. Why does the NMSE gain not reach the BLER?**

- Seen: NMSE is 0.6 to 4.4 dB better than LMMSE, but BLER is equal within
  statistical error (section 7).
- Guess, not tested: weak links cause most block errors, and the loss gives
  them little weight.
- Check: split NMSE and block errors by link power, for `geowm` and LMMSE.
- Check: compare the reported `err_var` with the measured error at each SNR. A
  wrong `err_var` would harm detection even if the estimate is good.
- Done when: the cause is known, and a short run with the fix (loss weights or
  `err_var` scaling) shows whether BLER improves on LMMSE.

**B. Can geometry help without the UE position?**

- Seen: a cloud from another site changes the NMSE by at most 0.06 dB, so the
  gain comes from the DMRS alone.
- Try, one at a time: a wider window (`geowm_window_prb`), more training sites,
  and an input that hides more of the DMRS.
- Measure: `net` against `wrong_cloud` and `no_cloud` in `val.csv`, on sites not
  used in training.
- Done when: `net` is clearly below `wrong_cloud`, or all three have failed. In
  that case drop the cloud: the DMRS-only network keeps nearly all the gain and
  is simpler.

### 9.2 Afterwards

Train fully, then compare with `tfm` and with an LMMSE using matched
covariances.
