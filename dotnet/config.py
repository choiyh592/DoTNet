"""Loads config.yaml and maps it onto the dataclasses each stage expects.

One YAML file is the single source of truth. Nothing else in the package holds a
default path, hyperparameter or cohort rule.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import yaml

DEFAULT_CONFIG = "config.yaml"

# Keys whose string values are filesystem paths. A relative value is resolved
# against the config file's directory *only if it contains a separator* -- so
# `data/x.csv` becomes absolute while a bare `tabpfn-....ckpt` is left alone for
# the tabpfn package to resolve from its own model directory.
_PATH_KEYS = {
    "internal_csv", "external_csv", "tabpfn_ckpt", "outdir", "ckpt_dir",
    "input_docx", "pdf_dir", "image_dir", "out_csv", "out_dir", "save_dir",
    "pretrained_image_dir", "from_cache", "libreoffice",
}


class Cfg(dict):
    """dict with attribute access, so cfg.eval.n_bootstrap reads naturally."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    __setattr__ = dict.__setitem__


def _wrap(o):
    if isinstance(o, dict):
        return Cfg({k: _wrap(v) for k, v in o.items()})
    if isinstance(o, list):
        return [_wrap(v) for v in o]
    return o


def _resolve_paths(node, root):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in _PATH_KEYS and isinstance(v, str) and v:
                if not os.path.isabs(v) and (os.sep in v or "/" in v):
                    node[k] = os.path.normpath(os.path.join(root, v))
            else:
                _resolve_paths(v, root)
    elif isinstance(node, list):
        for v in node:
            _resolve_paths(v, root)


def _apply_override(cfg: dict, expr: str) -> None:
    """Apply one `a.b.c=<yaml value>` override in place."""
    if "=" not in expr:
        raise SystemExit(f"--set expects key.path=value, got {expr!r}")
    key, raw = expr.split("=", 1)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            raise SystemExit(f"--set: no such config section {'.'.join(parts[:-1])!r}")
        node = node[p]
    if parts[-1] not in node:
        raise SystemExit(f"--set: no such config key {key!r}")
    node[parts[-1]] = yaml.safe_load(raw)


def load(path: str = DEFAULT_CONFIG, overrides: List[str] | None = None) -> Cfg:
    if not os.path.exists(path):
        raise SystemExit(f"config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    for expr in overrides or []:
        _apply_override(raw, expr)
    _resolve_paths(raw, os.path.dirname(os.path.abspath(path)))
    raw["_config_path"] = os.path.abspath(path)
    return _wrap(raw)


# ----------------------------------------------------------------------
# Mapping onto the stage dataclasses
# ----------------------------------------------------------------------

def to_eval_config(cfg: Cfg):
    """Build the inference `Config` and install the cohort-wide globals.

    FEATURE_COLS / HORIZONS are module globals in `inference` because the whole
    analysis half (and `explain`, which imports that module) reads them as such.
    Setting them here keeps the YAML the only place they are written down.
    """
    from . import inference as inf

    inf.FEATURE_COLS = list(cfg.feature_cols)
    inf.HORIZONS = list(cfg.horizons)
    inf.HORIZON_TO_LABEL = {h: f"adherence_{h}" for h in inf.HORIZONS}

    reg: Dict[str, Any] = {}
    for name, m in cfg.models.items():
        reg[name] = inf.ModelSpec(
            name=name, kind=m.get("kind", name),
            ckpt_dir=m.get("ckpt_dir", ""),
            ckpt_template=m.get("ckpt_template", ""),
            arch=dict(m.get("arch", {})),
        )

    ev, co, pa = cfg.eval, cfg.cohort, cfg.paths
    return inf.Config(
        internal_csv=pa.internal_csv, external_csv=pa.external_csv,
        tabpfn_ckpt=pa.tabpfn_ckpt, outdir=pa.outdir,
        id_col=co.id_col, date_col=co.date_col, internal_date_min=co.date_min,
        tabular_ignores_date_filter=co.tabular_ignores_date_filter,
        n_splits=co.n_splits, seed=co.seed,
        models=list(ev.models),
        horizons=list(ev.horizons if ev.get("horizons") else cfg.horizons),
        cohorts=list(ev.cohorts),
        threshold_policy=ev.threshold_policy,
        report_external_optimal=ev.report_external_optimal,
        icl_external_support=ev.icl_external_support,
        icl_support_sensitivity=ev.icl_support_sensitivity,
        icl_matched_support_size=ev.icl_matched_support_size,
        icl_matched_repeats=ev.icl_matched_repeats,
        n_bootstrap=ev.n_bootstrap, ece_bins=ev.ece_bins,
        from_cache=ev.from_cache,
        model_registry=reg,
    )


def to_explain_config(cfg: Cfg):
    """Build the ExplainConfig; unknown keys in the YAML are a hard error."""
    from .explain import ExplainConfig

    x = dict(cfg.explain)
    x["folds"] = list(x.get("folds", [0]))
    known = set(ExplainConfig.__dataclass_fields__)
    unknown = set(x) - known
    if unknown:
        raise SystemExit(f"unknown key(s) under `explain:` in the config: {sorted(unknown)}")
    return ExplainConfig(**x)
