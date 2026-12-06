"""Read NRX-style ``.cfg`` files without ``eval()`` (design 3.3).

The legacy ``Parameters`` class reads every option with ``RawConfigParser`` and
``eval()``s it. This reader accepts the same files but evaluates values with a
restricted AST walker: literals, containers, unary/binary arithmetic, and
``tf.<dtype>`` / ``np.<dtype>`` names, which become the plain string
``"<dtype>"`` (``tf.complex64`` -> ``"complex64"``). Anything else raises
``LegacyCfgError`` with the file, section and option.

Framework-neutral: must not import TensorFlow.
"""

from __future__ import annotations

import ast
import configparser
import io
import math
import operator
import tokenize
from pathlib import Path

__all__ = ["LegacyCfgError", "read_legacy_cfg", "parse_value", "flatten"]


class LegacyCfgError(ValueError):
    pass


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
# Module attributes that appear in legacy configs. Dtypes become strings;
# a few numeric constants keep their value.
_DTYPE_MODULES = ("tf", "np", "numpy", "tensorflow")
_CONSTANTS = {("np", "pi"): math.pi, ("numpy", "pi"): math.pi,
              ("math", "pi"): math.pi}


def _strip_comments(text: str) -> str:
    """Drop ``# ...`` comments (but not ``#`` inside strings)."""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type != tokenize.COMMENT:
                out.append(tok)
        return tokenize.untokenize(out)
    except (tokenize.TokenError, IndentationError):
        return text


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        vals = [_eval_node(e) for e in node.elts]
        return vals if isinstance(node, ast.List) else (
            tuple(vals) if isinstance(node, ast.Tuple) else set(vals))
    if isinstance(node, ast.Dict):
        return {_eval_node(k): _eval_node(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        key = (node.value.id, node.attr)
        if key in _CONSTANTS:
            return _CONSTANTS[key]
        if node.value.id in _DTYPE_MODULES:
            return node.attr
    if isinstance(node, ast.Name) and node.id in ("True", "False", "None"):
        return {"True": True, "False": False, "None": None}[node.id]
    raise LegacyCfgError(f"unsupported expression: {ast.dump(node)[:120]}")


def parse_value(text: str):
    """Evaluate one legacy option value."""
    src = _strip_comments(text).strip()
    # untokenize can leave line continuations / blank lines; normalise
    src = " ".join(line.strip() for line in src.splitlines() if line.strip())
    if not src:
        raise LegacyCfgError("empty value")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise LegacyCfgError(f"syntax error in {src[:80]!r}: {e.msg}") from None
    return _eval_node(tree)


def read_legacy_cfg(path) -> dict[str, dict[str, object]]:
    """Read a legacy ``.cfg`` into ``{section: {option: value}}``.

    Option names are lower-cased, as ``RawConfigParser`` does and as the
    legacy ``Parameters`` attributes are named.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cp = configparser.RawConfigParser()
    cp.read(path)
    out: dict[str, dict[str, object]] = {}
    for section in cp.sections():
        out[section] = {}
        for option in cp.options(section):
            try:
                out[section][option] = parse_value(cp.get(section, option))
            except LegacyCfgError as e:
                raise LegacyCfgError(f"{path}: [{section}] {option}: {e}") from None
    return out


def flatten(cfg: dict[str, dict[str, object]]) -> dict[str, object]:
    """Section-less view, as the legacy ``Parameters`` sees it (later sections
    overwrite earlier ones on duplicate keys, like ``setattr`` in order)."""
    flat: dict[str, object] = {}
    for opts in cfg.values():
        flat.update(opts)
    return flat
