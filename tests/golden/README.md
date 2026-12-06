# Golden results (phase 0)

Reference BLER points taken from the legacy code before anything is ported
(design doc, Part 4). Every later phase must reproduce them within Monte Carlo
error.

| File | What it is |
|---|---|
| `cases.py` | The cases: receiver, legacy script, config, SNR points, MC budget, seed |
| `record.py` | Runs the cases (one process each, one per GPU at a time) and writes `goldens.csv` |
| `_child.py` | Seeds Sionna/TF/NumPy, runs the legacy script unchanged, converts its results to JSON |
| `_rxlab_child.py` | Runs one case through the rxlab phase 1 path (`SimSource` + adapter + `E2EModel`) |
| `compare.py` | Compares a results CSV against `goldens.csv` with a two-proportion z-test |
| `goldens.csv` | The goldens: one row per (case, SNR point), counts not rates |
| `rxlab_phase1.csv` | The same cases run through the rxlab phase 1 path |
| `rxlab_phase3.csv` | All cases run on the canonical code (`rxlab/_tf`, phase 3) |
| `logs/` | Run logs (not in git) |

## Setup

All cases use the setup of `legacy/mdx_alan/eval_4x2_tdla`, so they can be
checked against the curves produced there under Sionna 0.18:
4 rx antennas, 2 active UEs, NTDLlow TDL-A at 56 m/s, 273 PRB, MCS 14
(MCS array index 1). Each SNR point runs exactly 100 × 30 slots = 6000 blocks;
the block-error target is out of reach, so the sample count does not depend on
the outcome. Seed 42.

## Running

```bash
conda activate rxlab                      # TF 2.15 + patched Sionna 0.19.2
python tests/golden/record.py --list
python tests/golden/record.py             # all cases, GPUs 0 and 1
python tests/golden/record.py mdx --gpus 1
python tests/golden/compare.py my_results.csv
```

`record.py` replaces the rows of the cases it runs and keeps the others.

## Checking the rxlab path (phase 1)

```bash
python tests/golden/record.py --via rxlab        # -> rxlab_phase1.csv
python tests/golden/compare.py tests/golden/rxlab_phase1.csv
```

`--via rxlab` builds each case with `rxlab.legacy.runner.build` (legacy
`Parameters` -> `SimSource` + receiver adapter -> `E2EModel`) and evaluates it
with the repo's own simulator, seeded like the legacy run. The runner repeats
the setup steps of the legacy evaluation script, so the same random numbers
are drawn: for the mdx_alan cases the block-error counts are identical to the
goldens and bit errors differ by a few bits out of millions (floating-point
order in a slightly different XLA graph). The deep-echo cases differ by a few
blocks, because deep-echo's own E2E graph has extra ops (effective channel,
casts) that change the numerics; they are well within Monte Carlo error. The
`git_sha` column ends in `+dirty` when `legacy/` or the Sionna submodule had
uncommitted changes.

The LMMSE and MultiStage cases compute covariance matrices first (1e6 samples,
several minutes at 273 PRB). The child seeds that sub-process too, so the
matrices, and therefore the BLER, are reproducible.

## Reading a z value

`compare.py` treats blocks as independent. The two UEs of one slot share a
batch, so the true variance is somewhat larger and |z| is overstated. Use
|z| > 3 as "look at this", not as proof of a regression.

## Checking the canonical code (phase 3)

```bash
python tests/golden/record.py --via canonical    # -> rxlab_phase3.csv
python tests/golden/compare.py tests/golden/rxlab_phase3.csv
```

Every case, the deep-echo ones included, is built from `rxlab/_tf` (the one
copy left after phase 3; see `docs/phase3-selection.md`) with the mdx_alan eval
recipe, and evaluated with the Evaluator's own MC loop
(`rxlab.eval.sim_metrics`). The deep-echo cases therefore check that the
deep-echo copies of LS/lin and MDX can be retired: they are compared with
goldens taken from the deep-echo code.

## Not yet covered

The design asks for goldens of deep-echo `chea16d` and `mdx_ntn`, and of SST
MDX on one Data Lake TFRecord. Their inputs are not in the repository:

- `chea16d` and `mdx_ntn` trained weights (not in `legacy/deep_echo/weights/`);
- the QuaDRiGa LEO NTN channel files `data/leo_ntn_channels_v73_*.mat`
  (`mdx_ntn`);
- SST weights (`legacy/site_specific_training/*/weights/`) and the finetuning
  TFRecords (`finetuning_datasets/*.tfrecord`, CAEZ license: never commit them).

Until they are available, the deep-echo cases run the deep-echo copies of the
LS/lin baseline and MDX on the common setup, which is also what the phase 3
selection needs. With the same seed they draw the same random numbers as the
mdx_alan runs, so their counts match almost exactly. The deep-echo MultiStage
is not included: it runs out of memory at 273 PRB on a 48 GB GPU.
