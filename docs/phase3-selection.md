# Phase 3: one copy of each component

Design Part 4, phase 3: pick one implementation of MDX, NRX, CHEA, MultiStage
and ARA from the three repos, keep it as TF code until Part 5, and show that
the goldens still match with only that copy in use.

## Result

The canonical code is `rxlab/_tf/`, a copy of `legacy/mdx_alan/utils`
(git 88d3407). `activate("rxlab")` loads it in-process: no `cd`, no `sys.path`
entry, no top-level `utils` package, so it can run next to one legacy repo.
Experiments use it by default (`repo: rxlab`).

Changes against the copy (all marked `rxlab` in the code):

1. `paths.py`: configs, weights, data and results are found through it instead
   of `../` relative to the working directory. They default to
   `legacy/mdx_alan`, where configs, weights and covariance matrices still live.
2. MDX and NRX `call(..., h_ls=None)`, as in `legacy/site_specific_training`.
   MDX keeps its own error variance and replaces only `h_hat`; NRX skips its
   initial estimate. The Data Lake *training* path of the SST copies (encoded
   bits as labels, DMRS-masked loss) is not ported: training moves to the
   PyTorch Trainer (Part 5).
3. `snr_axis.py` (a command-line helper) is not copied.

Golden check (`python tests/golden/record.py --via canonical`, then
`compare.py tests/golden/rxlab_phase3.csv`): all 21 points within MC error.
For the five mdx_alan cases (LS/lin, LMMSE, MultiStage, MDX, NRX) the
block-error counts are identical to the goldens and bit errors differ by at
most 4 out of millions. The two deep-echo cases, now run on the canonical
code, are a few blocks from the deep-echo goldens (|z| <= 0.07, same as in
phase 1), so the deep-echo copies of LS/lin and MDX can be retired.

Also checked: passing MDX's or NRX's own LS estimate as `h_ls` leaves the
decoded bits and the refined estimate bit-identical
(`RXLAB_GPU_TESTS=1 pytest tests/test_canonical.py`).

## Component by component

Diff sizes are changed lines against mdx_alan's file.

| Component | mdx_alan | deep-echo | SST | Chosen |
|---|---|---|---|---|
| MDX `md_rx.py` | 2390 lines: iterations, ARA front end, OAMP, LMMSE paths | `receivers/md_rx.py`, 1827 lines (1374 changed): a trimmed copy of an older mdx_alan version | `mdx/utils/md_rx.py`, 2922 lines (933 changed): older MDX plus `h_ls`, Data Lake loss, ONNX wrapper, `NRPreprocessing` | mdx_alan, plus SST's `h_ls` |
| NRX `neural_rx.py` | 2104 lines | 28 changed lines, all comments plus a Sionna bootstrap | `mdx/` copy: `h_ls` (33 lines); `neural_rx/` copy: Data Lake loss (160 lines); `nrx_duidd/`: comments (14 lines) | mdx_alan, plus `h_ls` |
| MultiStage | windowed, any `s`/`f`/`t` order, DMRS-row-only Wiener stages | port of an older mdx_alan commit (d41be4b), without `parse_order`, `NoTimeLMMSEInterpolator`, `TimeLinearInterpolator`. Runs out of memory at 273 PRB | none | mdx_alan |
| CHEA | `chea_estimator.py`: the deep-echo network, copied verbatim (deep-echo commit 97c89cb), plus the `CHEAChannelEstimator` wrapper | `blocks/chea.py`: the same network plus `@register_block` | none | one network; the wrapper exists only in mdx_alan |
| ARA | `ara_estimator.py`: the network plus `ARAChannelEstimator` | `blocks/ara.py`: the same network plus the `ARA` block | none | as for CHEA |
| Baselines (LS/lin, LMMSE, K-best, OAMP, MMNet, ...) | `baseline_rx.py`, 965 lines, the most estimators and detectors | 603 lines; also returns `h_hat` | 455–489 lines, older | mdx_alan |
| `Parameters` | 638 lines | 989 lines: also generic CDL and `OFDMDataset` (QuaDRiGa NTN) | 439–575 lines: Data Lake | mdx_alan, for now (see below) |

CHEA and ARA are not compared on goldens: the two copies of each network are
the same code, and no golden covers them. The deep-echo `chea16d` weights are
missing; mdx_alan has ARA weights only for CDL configs.

## Still on the legacy path

- **deep-echo graph receivers** (`deep_echo`, `deep_echo_kbest`, `nrx_kbest`):
  `DeepEcho5G`, the block registry and the blocks, together with deep-echo's
  `Parameters` (generic CDL, NTN `OFDMDataset`). No weights or goldens exist
  for them here. In Part 5 the blocks are registered directly in PyTorch.
  Until then they run with `repo: deep_echo`. Their CHEA and ARA blocks are
  the same networks as in `rxlab/_tf`.
- **SST**: DUIDD (`nrx_duidd`) and the Data Lake channel. `DataLakeSource` is
  phase 4, which uses the `h_ls` input added here.
- `legacy/` stays unchanged as the reference the goldens were taken from.
