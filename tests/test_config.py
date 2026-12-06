"""Framework-neutral config code: legacy .cfg reader and presets."""

import glob
import subprocess
import sys
from pathlib import Path

import pytest

from rxlab.config.legacy_cfg import LegacyCfgError, flatten, parse_value, read_legacy_cfg
from rxlab.config.presets import PRESETS, legacy_recipe, preset

ROOT = Path(__file__).resolve().parents[1]


def test_neutral_modules_do_not_import_torch_or_sionna():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['sionna'] = None; "
            "import rxlab.config.legacy_cfg, rxlab.config.presets; "
            "sys.path.insert(0, 'tests/golden'); import cases, compare")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize("text,value", [
    ("4", 4), ("2140000000.0", 2.14e9), ("'codebook' # comment", "codebook"),
    ("[[0], [2]]", [[0], [2]]), ("tf.complex64", "complex64"),
    ("tf.float32 # dtype", "float32"), ("200e3", 200e3), ("-2.", -2.0),
    ("{'a': [1, 2], # x\n 'b': True}", {"a": [1, 2], "b": True}),
    ("'a#b'", "a#b"), ("2*np.pi", 2 * 3.141592653589793), ("None", None),
])
def test_parse_value(text, value):
    assert parse_value(text) == pytest.approx(value) if isinstance(value, float) \
        else parse_value(text) == value


@pytest.mark.parametrize("text", ["__import__('os')", "open('x')", "x + 1", ""])
def test_parse_value_rejects_code(text):
    with pytest.raises(LegacyCfgError):
        parse_value(text)


def test_all_configs_parse():
    files = glob.glob(str(ROOT / "assets/config/*.cfg"))
    assert len(files) > 30
    for f in files:
        read_legacy_cfg(f)


def test_mdx_config_values():
    cfg = read_legacy_cfg(ROOT / "assets/config/mdx_res_blocks2_var_mcs_it1_ext.cfg")
    flat = flatten(cfg)
    assert flat["label"] == "mdx_res_blocks2_var_mcs_it1_ext"
    assert flat["mcs_index"] == [9, 14, 19]
    assert flat["nrx_dtype"] == "float32"
    assert cfg["training"]["training_schedule"]["batch_size"] == [128, 128, 128]


def test_presets_cover_legacy_systems():
    for name in ("baseline_lslin_lmmse", "baseline_cnn_nofft_kbest", "mdx", "nrx",
                 "hybrid_a", "deep_echo", "lslin_duidd", "nrx_kbest"):
        assert preset(name).legacy_system in (name, "hybrid")
    s = preset("baseline_cnn_nofft_kbest")
    assert (s.type, s.estimator, s.detector) == ("modular",
                                                  {"type": "cnn", "do_fft": False}, "kbest")
    with pytest.raises(KeyError):
        preset("baseline_nonsense_lmmse")


def test_spec_hash_ignores_repos_and_distinguishes_specs():
    hashes = {preset(n).spec_hash() for n in PRESETS}
    assert len(hashes) == len(PRESETS)


def test_golden_recipes_are_verified():
    for name in ("baseline_lslin_lmmse", "baseline_lmmse_lmmse",
                 "baseline_multistage_lmmse", "mdx", "nrx"):
        assert legacy_recipe(name).verified
    assert legacy_recipe("baseline_lmmse_lmmse").batch == "small"
    with pytest.raises(KeyError):
        legacy_recipe("deep_echo")


def test_recipes_are_per_repo():
    assert legacy_recipe("mdx").set_num_it
    assert not legacy_recipe("mdx", "deep_echo").set_num_it
    assert legacy_recipe("baseline_lslin_lmmse", "deep_echo").verified
    with pytest.raises(KeyError):      # not transcribed for deep-echo yet
        legacy_recipe("baseline_lmmse_lmmse", "deep_echo")
