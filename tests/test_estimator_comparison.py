"""BLER / NMSE comparison of MultiStage, ARA, CHEA and geowm with the baselines (CPU)."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_geowm import NET
from test_panel_baselines import root  # noqa: F401  (fixture)


def test_comparison(root, monkeypatch):  # noqa: F811
    from rxlab._torch import paths
    from rxlab.cov import rt
    from rxlab.eval import estimator_comparison as ec, panel_baselines as pb
    from rxlab.train import weights as W
    from rxlab.train.chest import _weights, build
    monkeypatch.setattr(pb, "Baselines", pb.Baselines)          # restored after main()
    # the space filter of "sft" on 64 antennas takes minutes on a CPU
    monkeypatch.setattr(ec, "MS", {"ms_f_2-2": ec.MS["ms_f_2-2"]})
    cfg = "g.cfg"
    fn = root / cfg
    small = dict(NET, ant_shape=(2, 4, 8), ant_patch=(2, 2, 2), beam_domain=True)
    text, n = re.subn(r"^geowm_net = \{.*?\}", f"geowm_net = {small}", fn.read_text(),
                      flags=re.M | re.S)                        # the full one is slow to build
    assert n == 1
    fn.write_text(text)
    rt.main([cfg, "--ues-per-site", "8", "--batch-size", "2", "--device", "cpu"])
    from rxlab._torch.baseline_rx import _geowm_estimator
    base = rt.site_parameters(cfg, _sites(cfg)[1][0])
    ns = SimpleNamespace(sp=base, tx=base.transmitters[0], device=torch.device("cpu"))
    for m in ("ara", "chea"):                                   # untrained: hand on LS + linear
        W.save_weights(build(ns, m)[1], _weights(base.label, m, paths.WEIGHTS_DIR))
    est = _geowm_estimator(base, ns.tx.resource_grid, dict(
        dmrs_length=1, dmrs_additional_position=1, num_cdm_groups_without_data=2))
    W.save_weights(est._net, _weights(base.label, "geowm", paths.WEIGHTS_DIR))

    d = root / "cmp"
    args = [cfg, "--out", str(d), "--weights-dir", paths.WEIGHTS_DIR, "--ebno", "20", "--slots", "1",
            "--cal-slots", "1", "--batch-size", "1", "--device", "cpu", "--sites", _sites(cfg)[1][0]]
    ec.main(args)
    cal = json.loads((d / "calibration.json").read_text())
    names = {"ls", "lmmse_joint", *ec.MS, "ara", "chea", "geowm"}
    assert set(cal["mse"]) == names and cal["settings"]["sites"] == _sites(cfg)[0]
    z = np.load(next(d.glob("*_+20.0.npz")))
    assert {k[4:] for k in z.files if k.startswith("err_")} == {
        "perfect", *names, *(f"{n}_cal" for n in names)}
    assert z["se_perfect"].sum() == 0 and z["power_ls"].sum() > 0
    np.testing.assert_allclose(z["se_ara"], z["se_ls"], rtol=1e-3)
    np.testing.assert_allclose(z["se_geowm"], z["se_ls"], rtol=1e-3)
    np.testing.assert_array_equal(z["se_chea"], z["se_chea_cal"])   # same estimate, other variance
    with pytest.raises(SystemExit, match="other settings"):
        ec.main([*args, "--cal-slots", "4"])


def _sites(cfg):
    from rxlab._torch.parameters import Parameters
    sp = Parameters(cfg, system="dummy")
    return list(sp.geo_config), list(sp.geo_config_eval_sites)
