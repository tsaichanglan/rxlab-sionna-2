"""Framework-neutral phase 2 code: ResultStore, importer, experiment spec,
compare, plot. Runs without torch / Sionna and without a GPU."""

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rxlab.eval.experiment import ExperimentError, load_experiment, snr_grid
from rxlab.results.compare import compare_sources
from rxlab.results.importers import LegacyFormatError, legacy_rows, load_legacy_pickle
from rxlab.results.store import ResultStore

ROOT = Path(__file__).resolve().parents[1]
# stored TF results live in the TF repo (next to this one, or RXLAB_TF_REPO)
TF_REPO = Path(os.environ.get("RXLAB_TF_REPO", ROOT.parent / "rxlab"))
LEGACY_4X2 = TF_REPO / "legacy/mdx_alan/eval_4x2_tdla"


def test_phase2_neutral_modules_do_not_import_torch_or_sionna():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['sionna'] = None; "
            "import rxlab.results.store, rxlab.results.importers, rxlab.results.compare, "
            "rxlab.eval.experiment, rxlab.plot.figures, rxlab.cli; "
            "from rxlab.cli import main; "
            "main(['show', 'experiments/eval_4x2_tdla']); "
            "main(['eval', 'experiments/eval_4x2_tdla', '--list'])")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                   capture_output=True)


def _row(**kw):
    base = dict(source="rxlab", receiver_key="mdx", config_hash="c", num_tx=2, mcs=14,
                mcs_arr_eval_idx=1, n_prb=273, snr_db=1.0, bit_err=10, n_bits=1000,
                blk_err=3, n_blocks=30)
    base.update(kw)
    return base


def test_store_rates_from_counts_and_resume_combines(tmp_path):
    s = ResultStore(tmp_path)
    s.append([_row(), _row(snr_db=2.0, blk_err=0, bit_err=0)], run_id="a")
    s.append([_row(blk_err=5, n_blocks=70, bit_err=30, n_bits=3000)], run_id="b")
    df = s.load().sort_values("snr_db")
    assert len(df) == 2
    r = df.iloc[0]
    assert (r.blk_err, r.n_blocks) == (8, 100) and r.bler == pytest.approx(0.08)
    assert r.ber == pytest.approx(40 / 4000)
    assert set(r.run_id.split(",")) == {"a", "b"}
    assert df.iloc[1].bler == 0
    assert len(s.load(dedupe=False)) == 3
    with pytest.raises(FileExistsError):
        s.append([_row()], run_id="a")


def test_store_distinguishes_mcs_and_rate_only_rows(tmp_path):
    s = ResultStore(tmp_path)
    # same mcs_arr_eval_idx, different MCS (single-MCS models): not combined
    s.append([_row(mcs=9, mcs_arr_eval_idx=0), _row(mcs=19, mcs_arr_eval_idx=0)], run_id="a")
    s.append([dict(source="legacy-import", receiver_key="x", snr_db=0.0,
                   ber_reported=0.1, bler_reported=0.5)], run_id="b")
    df = s.load()
    assert len(df) == 3
    assert df[df.receiver_key == "x"].bler.item() == 0.5
    with pytest.raises(KeyError):
        s.append([dict(_row(), typo=1)], run_id="c")
    assert s.remove(source="legacy-import") == 1
    assert len(s.load()) == 2


def _fake_pickle(path, fields):
    snr = np.array([0.0, 1.0, 2.0])
    k = ("Model Driven Receiver", 2, 1)
    data = [snr, {k: np.array([.1, .01, 0.])}, {k: np.array([.5, .1, 0.])},
            {k: np.array([100, 10, 0])}, {k: np.array([50, 10, 0])},
            {k: np.array([1000, 1000, 1000])}, {k: np.array([100, 100, 100])},
            {k: snr + 0.5}][:fields]
    path.write_bytes(pickle.dumps(data))


@pytest.mark.parametrize("fields", [3, 7, 8])
def test_importer_positional_formats(tmp_path, fields):
    p = tmp_path / "x_results"
    _fake_pickle(p, fields)
    rows = legacy_rows(p, mcs=[9, 14, 19], n_prb=273, experiment="t")
    assert len(rows) == 2                       # trailing zero point dropped
    r = rows[0]
    assert (r["receiver_key"], r["num_tx"], r["mcs_arr_eval_idx"], r["mcs"]) == ("mdx", 2, 1, 14)
    assert r["snr_db"] == (0.5 if fields == 8 else 0.0)
    if fields >= 7:
        assert (r["blk_err"], r["n_blocks"]) == (50, 100) and "bler_reported" not in r
    else:
        assert r["bler_reported"] == 0.5 and "n_blocks" not in r


def test_importer_metric_dict_and_unknown_names(tmp_path):
    p = tmp_path / "y_results"
    k = ("Baseline - Fancy+LMMSE (x)", 1, 0)
    p.write_bytes(pickle.dumps({"snr": {k: np.array([0., 1.])}, "ber": {k: np.array([.1, .01])},
                                "bler": {k: np.array([.9, .2])}, "nmse": {k: np.array([.1, .05])}}))
    rows = legacy_rows(p)
    assert [r["receiver_key"] for r in rows] == ["legacy:baseline_fancy_lmmse_x"] * 2
    assert rows[1]["bler_reported"] == 0.2 and rows[1]["nmse"] == 0.05
    rows = legacy_rows(p, names={k[0]: "fancy"})
    assert rows[0]["receiver_key"] == "fancy"
    p.write_bytes(pickle.dumps({"latency": 1}))
    with pytest.raises(LegacyFormatError):
        load_legacy_pickle(p)


@pytest.mark.skipif(not (LEGACY_4X2 / "baselines_4x2_tdla_results").exists(),
                    reason="legacy results not checked out")
def test_importer_reads_real_pickle_without_torch():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['sionna'] = None; "
            "from rxlab.results.importers import load_legacy_pickle as f; "
            f"d = f('{LEGACY_4X2}/baselines_4x2_tdla_results'); "
            "assert ('Baseline - LS/lin+LMMSE', 2, 1) in d, list(d)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_snr_grid():
    assert snr_grid({"start": -1, "stop": 1, "step": 0.5}) == [-1, -0.5, 0, 0.5, 1]
    assert snr_grid([3, 4]) == [3.0, 4.0]


def _write_exp(tmp_path, extra=""):
    p = tmp_path / "experiment.yaml"
    p.write_text(f"""
name: t
repo: rxlab
eval: {{n_size_bwp_eval: 4}}
mcs_index: [9, 14, 19]
receivers:
  mdx: {{config: a.cfg}}
  nrx_mcs9: {{key: nrx, preset: nrx, config: b.cfg, mcs_index: [9], sweep: {{mcs_arr_eval_idx: [0]}}}}
sweep:
  num_tx: [1, 2]
  mcs_arr_eval_idx: [0, 2]
  snr_db: {{start: 0, stop: 2}}
  stop: {{max_mc_iter: 10}}
{extra}""")
    return p


def test_experiment_runs_and_overrides(tmp_path):
    exp = load_experiment(_write_exp(tmp_path), ["sweep.snr_db.stop=1",
                                                 "receivers.mdx.eval.n_size_bwp_eval=8"])
    mdx, nrx = exp.receiver_runs()
    assert mdx.snr_db == [0.0, 1.0] and mdx.eval["n_size_bwp_eval"] == 8
    assert mdx.receiver_key == "mdx" and mdx.mcs_of(1) == 14
    assert (nrx.key, nrx.receiver_key, nrx.preset, nrx.mcs_arr_eval_idx) == ("nrx_mcs9", "nrx", "nrx", [0])
    assert nrx.mcs_of(0) == 9 and nrx.eval["n_size_bwp_eval"] == 4
    assert mdx.config_hash("mdx_alan") != nrx.config_hash("mdx_alan")
    # the canonical code is a copy of mdx_alan's: its runs combine with those
    assert mdx.config_hash("rxlab") == mdx.config_hash("mdx_alan")
    assert exp.repo == "rxlab"
    from rxlab.eval.evaluator import tasks_of
    assert [str(t) for t in tasks_of(exp)][:2] == ["mdx:1:0", "mdx:1:2"]
    assert len(tasks_of(exp)) == 6


@pytest.mark.parametrize("extra,msg", [("sweeps: {}", "unknown keys"),
                                       ("legacy_repo: mdx_alan", "is now 'repo'"),
                                       ("figures: [{name: f, metrc: bler}]", "unknown keys")])
def test_experiment_rejects_typos(tmp_path, extra, msg):
    with pytest.raises(ExperimentError, match=msg):
        load_experiment(_write_exp(tmp_path, extra))
    with pytest.raises(ExperimentError, match="unknown keys"):
        load_experiment(_write_exp(tmp_path), ["sweep.stop.max_mc_iters=3"])


def test_compare_and_plot(tmp_path):
    s = ResultStore(tmp_path / "r")
    s.append([_row(snr_db=x, blk_err=k, n_blocks=1000) for x, k in [(0, 500), (1, 100), (2, 10)]],
             run_id="a")
    s.append([_row(source="legacy-import", config_hash=None, snr_db=x, blk_err=k, n_blocks=1000)
              for x, k in [(0, 510), (1, 160), (2, 9)]], run_id="b")
    df = s.load()
    m = compare_sources(df)
    assert list(m.snr_db) == [0, 1, 2]
    assert abs(m.z[0]) < 1 and m.z[1] < -3
    from rxlab.plot.figures import plot_figure
    path = plot_figure(df, dict(name="f", metric="bler", facet="mcs", row="num_tx"), tmp_path)
    assert path.stat().st_size > 1000


def test_shipped_experiments_load():
    for p in sorted((ROOT / "experiments").glob("*/experiment.yaml")):
        exp = load_experiment(p)
        assert exp.receiver_runs() and exp.figures
        if exp.imports and not TF_REPO.exists():
            continue                    # stored TF results not available here
        for imp in exp.imports:
            assert exp.import_path(imp).exists(), imp["file"]


def test_store_compact(tmp_path):
    s = ResultStore(tmp_path)
    for i in range(3):
        s.append([_row(snr_db=float(i))], run_id="r", shard=f"r-{i}")
    before = s.load()
    assert s.compact("all").name == "all.parquet"
    assert [p.name for p in tmp_path.glob("*.parquet")] == ["all.parquet"]
    assert s.load().drop(columns="created_at").equals(before.drop(columns="created_at"))


def test_needs_simulation_replays_stop_rule():
    from rxlab.eval.evaluator import needs_simulation
    stop = dict(max_mc_iter=10, target_bler=1e-2)
    pt = lambda k, n=1000: dict(bit_err=k, n_bits=n * 10, blk_err=k, n_blocks=n)  # noqa: E731
    assert needs_simulation([0, 1, 2], {}, stop)
    assert needs_simulation([0, 1, 2], {0.0: pt(500)}, stop)
    assert not needs_simulation([0, 1, 2], {0.0: pt(500), 1.0: pt(5)}, stop)   # BLER < target
    assert not needs_simulation([0, 1, 2], {0.0: pt(0)}, stop)                # no errors
    assert needs_simulation([0, 1], {0.0: pt(0)}, dict(stop, early_stop=False))

