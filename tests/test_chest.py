"""ARA / CHEA training on the geowm channel and the NMSE comparison (CPU)."""

import csv

import pytest
import torch

from test_geowm import _params, rt_root  # noqa: F401  (fixture)


def _sites_cfg(root):
    """g.cfg with s0 for training and s1 for evaluation."""
    p = root / "config" / "g.cfg"
    t = p.read_text().replace("geo_config = ['geo/s0.yaml', 'geo/s1.yaml']",
                              "geo_config = ['geo/s0.yaml']\n"
                              "geo_config_eval_sites = ['geo/s1.yaml']")
    p.write_text(t)


def test_ls_input_is_the_wrappers_own(rt_root):  # noqa: F811
    from rxlab.train.chest import build
    from rxlab.train.geowm import GeoWMTask
    from sionna.phy.nr import PUSCHLSChannelEstimator
    task = GeoWMTask(_params(), torch.device("cpu"))
    b = task.source.sample(1, 5., mcs_arr_eval_idx=0)
    for m in ("ara", "chea"):
        est, _ = build(task, m)
        est._pilot_pattern = task.est._pilot_pattern
        h, _ = PUSCHLSChannelEstimator.call(est, b.y, b.no)
        torch.testing.assert_close(h, task.est.classical(b.y, b.no)[0])


def test_train_and_compare(rt_root, tmp_path):  # noqa: F811
    from rxlab.train import geowm
    from rxlab.train.chest import _weights, compare, train
    from rxlab.train import weights as W
    _sites_cfg(rt_root)
    kw = dict(device="cpu", out_dir=tmp_path, num_iter=2, batch_size=1, log_every=1, warmup=1)
    for m in ("ara", "chea"):
        fn = train("g.cfg", m, logdir=tmp_path / m, **kw)
        assert fn == _weights(_params().label, m, tmp_path) and fn.exists()
        rows = list(csv.DictReader(open(tmp_path / m / "train.csv")))
        assert len(rows) == 2 and rows[-1]["skipped"] == "0"
    task = geowm.GeoWMTask(_params(), torch.device("cpu"))
    W.save_weights(task.est._net, geowm.weights_path(_params().label, tmp_path))
    rows = compare("g.cfg", ["ara", "chea", "geowm"], [10.], batches=2, batch_size=1,
                   device="cpu", weights_dir=tmp_path, out=tmp_path / "n.csv")
    r = {x["estimator"]: x["nmse_db"] for x in rows if x["site"] == "all"}
    assert set(r) == {"ls_lin", "ara", "chea", "geowm", "geowm_no_cloud", "geowm_wrong_cloud"}
    assert r["geowm"] == pytest.approx(r["ls_lin"], abs=1e-2)        # untrained: no correction
    assert len(list(csv.DictReader(open(tmp_path / "n.csv")))) == 12
    assert {x["site"] for x in rows} == {"all", "s1"}
