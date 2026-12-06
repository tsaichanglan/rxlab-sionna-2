"""Directories the receiver code reads (``config``, ``weights``, ``data``,
``results``).

Sionna 2 port: they default to ``assets/`` at the repo root, where the
``.cfg`` files and weights of ``legacy/mdx_alan`` were copied (the TF code read
them from ``legacy/mdx_alan``). Set them with :func:`set_root`.
"""

import os

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.path.join(_REPO_ROOT, "assets")
CONFIG_DIR = os.path.join(ROOT, "config")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")


def set_root(root):
    """Point all four directories at ``root/{config,weights,data,results}``."""
    global ROOT, CONFIG_DIR, WEIGHTS_DIR, DATA_DIR, RESULTS_DIR
    ROOT = os.path.abspath(root)
    CONFIG_DIR = os.path.join(ROOT, "config")
    WEIGHTS_DIR = os.path.join(ROOT, "weights")
    DATA_DIR = os.path.join(ROOT, "data")
    RESULTS_DIR = os.path.join(ROOT, "results")
