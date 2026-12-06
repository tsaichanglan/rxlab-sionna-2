"""Figures from ResultStore queries (design 3.9).

A figure spec (``figures:`` in experiment.yaml):

```yaml
- name: bler_4x2_tdla          # figs/<name>.png
  metric: bler                 # bler | ber
  x: snr_db
  facet: mcs                   # one panel column per value
  row: num_tx                  # optional: one panel row per value
  receivers: [mdx, nrx]        # default: all in the store
  sources: [rxlab, legacy-import]   # default: both; imports are drawn dashed-thin
  num_tx: 2                    # filters (scalar or list)
  xlim: [[-4, 8], [-2, 9], [0, 11.5]]   # one per panel (row-major), or one for all
  ylim: [7e-4, 1.1]
```

Framework-neutral: must not import TensorFlow.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

__all__ = ["load_styles", "plot_figure", "style_of"]

_STYLES = Path(__file__).with_name("styles.yaml")
_SOURCE_LABEL = {"rxlab": "", "legacy-import": " (legacy)"}


def load_styles(path=None) -> dict:
    return yaml.safe_load(Path(path or _STYLES).read_text())


def style_of(key, styles):
    s = dict(styles.get("_default", {}))
    s.update(styles.get(key, {}))
    s.setdefault("label", key)
    return s


def _facet_title(facet, value, df):
    if facet == "num_tx":
        return f"{int(value)} UE" + ("s" if int(value) > 1 else "")
    if facet == "mcs":
        return f"MCS {int(value)}"
    if facet == "mcs_arr_eval_idx":
        mcs = df.loc[df[facet] == value, "mcs"].dropna().unique()
        return f"MCS {int(mcs[0])}" if len(mcs) == 1 else f"MCS index {value}"
    return f"{facet} = {value}"


def plot_figure(df: pd.DataFrame, spec: dict, out_dir, styles=None) -> Path:
    styles = styles or load_styles()
    metric, x = spec.get("metric", "bler"), spec.get("x", "snr_db")
    col_f, row_f = spec.get("facet"), spec.get("row")
    d = df.copy()
    for col in ("num_tx", "mcs_arr_eval_idx", "mcs"):
        if col in spec and spec[col] is not None:
            v = spec[col]
            d = d[d[col].isin(v if isinstance(v, list) else [v])]
    if spec.get("receivers"):
        d = d[d["receiver_key"].isin(spec["receivers"])]
    sources = spec.get("sources") or ["rxlab", "legacy-import"]
    d = d[d["source"].isin(sources)]
    d = d[d[metric].notna() & (d[metric] > 0)]          # log scale: drop zero points
    if d.empty:
        raise ValueError(f"figure {spec.get('name')}: no rows after filtering")
    cols = sorted(d[col_f].dropna().unique()) if col_f else [None]
    rows = sorted(d[row_f].dropna().unique()) if row_f else [None]
    panels = [(r, c) for r in rows for c in cols]
    if row_f:
        nrows, ncols = len(rows), len(cols)
    else:
        ncols = spec.get("ncols", len(cols))
        nrows = int(np.ceil(len(cols) / ncols))
    figsize = spec.get("figsize", (4.6 * ncols, 3.6 * nrows + 0.8))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    order = list(spec.get("receivers") or [k for k in styles if k in set(d["receiver_key"])])
    order += sorted(set(d["receiver_key"]) - set(order))

    def per_panel(v, i):
        """A limit: one for all panels, or a list with one per panel (row-major)."""
        if v is None:
            return None
        return v[i] if isinstance(v[0], (list, tuple)) else v

    handles = {}
    for i, (rv, cv) in enumerate(panels):
        ax = axes.flat[i]
        dd = d
        if rv is not None:
            dd = dd[dd[row_f] == rv]
        if cv is not None:
            dd = dd[dd[col_f] == cv]
        for key in order:
            for src in sources:
                c = dd[(dd["receiver_key"] == key) & (dd["source"] == src)].sort_values(x)
                if c.empty:
                    continue
                st = style_of(key, styles)
                imported = src != "rxlab"
                label = st["label"] + _SOURCE_LABEL.get(src, f" ({src})")
                (h,) = ax.semilogy(c[x], c[metric], color=st["color"],
                                   linestyle=":" if imported else st["linestyle"],
                                   marker=st["marker"], ms=5 if imported else 6,
                                   mfc="none" if imported else st["color"],
                                   lw=1.2 if imported else 2.0, alpha=0.85 if imported else 1.0,
                                   label=label)
                handles.setdefault(label, h)
        if (xl := per_panel(spec.get("xlim"), i)) is not None:
            ax.set_xlim(xl)
        if (yl := per_panel(spec.get("ylim"), i)) is not None:
            ax.set_ylim(yl)
        ax.grid(True, which="both", color="#d9d9d9", lw=0.5)
        if i // ncols == nrows - 1 or row_f is None:
            ax.set_xlabel("SNR [dB]" if x == "snr_db" else x)
        if i % ncols == 0:
            ax.set_ylabel(metric.upper())
        title = " · ".join(_facet_title(f, v, d) for f, v in ((row_f, rv), (col_f, cv))
                           if v is not None)
        if title:
            ax.set_title(title, fontsize=10)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    # one legend for the figure; imported (legacy) curves: dotted, open markers
    fig.legend(handles.values(), handles.keys(), loc="upper center",
               ncol=min(len(handles), 5), fontsize=9, frameon=False)
    if spec.get("title"):
        fig.suptitle(spec["title"], y=0.995)
    top = 1 - (0.1 + 0.22 * int(np.ceil(len(handles) / 5))) / figsize[1]
    fig.tight_layout(rect=(0, 0, 1, top))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec['name']}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
