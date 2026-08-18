"""Smallest set of checks that fail if the merge broke something.

    python test_smoke.py          # no data, no checkpoints, no GPU

Covers the wiring the four stages share: config loading and validation, the
config -> dataclass mapping, model shapes, and the legacy-checkpoint key
remapping. The heavier numerical checks live in the stages themselves:

    python -m dotnet infer   --self-test     # metrics/stats/tables/figures
    python -m dotnet explain --self-test     # Shapley + interaction estimators
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotnet import config as cfgmod

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


def test_config_loads_and_resolves_paths():
    cfg = cfgmod.load(CONFIG)
    assert len(cfg.feature_cols) == 26, len(cfg.feature_cols)
    assert cfg.feature_cols[:2] == ["SEX", "AGE"]
    # relative path with a separator -> absolute
    assert os.path.isabs(cfg.paths.internal_csv)
    # bare filename -> untouched, so the tabpfn package resolves it itself
    assert cfg.paths.tabpfn_ckpt == "tabpfn-v3-classifier-v3_20260417_binary.ckpt"


def test_overrides():
    cfg = cfgmod.load(CONFIG, ["eval.n_bootstrap=7", 'eval.horizons=["5yr"]',
                               "cohort.date_min=null"])
    assert cfg.eval.n_bootstrap == 7
    assert cfg.eval.horizons == ["5yr"]
    assert cfg.cohort.date_min is None


def test_override_of_unknown_key_is_rejected():
    for bad in ["eval.no_such_key=1", "nope.x=1", "eval.n_bootstrap"]:
        try:
            cfgmod.load(CONFIG, [bad])
        except SystemExit:
            continue
        raise AssertionError(f"{bad!r} should have been rejected")


def test_eval_config_installs_globals():
    from dotnet import inference as inf
    cfg = cfgmod.load(CONFIG)
    ecfg = cfgmod.to_eval_config(cfg)
    assert inf.FEATURE_COLS == list(cfg.feature_cols)
    assert inf.HORIZON_TO_LABEL["5yr"] == "adherence_5yr"
    assert ecfg.n_splits == 5 and ecfg.seed == 42
    assert set(ecfg.model_registry) == {"tabular", "image", "mm_fcn", "mm_icl"}
    assert ecfg.model_registry["mm_fcn"].ckpt_template == "best_{label}_fold_{fold}.pt"


def test_explain_config_rejects_unknown_keys():
    cfg = cfgmod.load(CONFIG)
    xcfg = cfgmod.to_explain_config(cfg)
    assert xcfg.model == "mm_fcn" and xcfg.folds == [0]
    cfg.explain["typo_key"] = 1
    try:
        cfgmod.to_explain_config(cfg)
    except SystemExit:
        return
    raise AssertionError("an unknown key under `explain:` should be rejected")


def test_model_forward_shapes():
    import torch
    from dotnet.models import AttentionClassifier, DoTPFN, DoTPFN_Parametric

    n, tokens, tab_dim = 6, 20, 192
    doc = torch.randn(n, tokens, 128)
    tab = torch.randn(n, tab_dim)

    assert AttentionClassifier(embed_dim=128, num_heads=8)(doc).shape == (n,)

    logits, reg = DoTPFN_Parametric(tab_embed_dim=tab_dim, d_model=256)(tab, doc)
    assert logits.shape == (n,) and float(reg) == 0.0

    icl = DoTPFN(tab_embed_dim=tab_dim, d_model=256, num_heads=8)
    logits, _ = icl(tab, doc, torch.randint(0, 2, (n,)), tab[:3], doc[:3])
    assert logits.shape == (3,), logits.shape


def test_icl_queries_do_not_leak_into_each_other():
    """A query's prediction must not change with which other queries are batched."""
    import torch
    from dotnet.models import DoTPFN

    torch.manual_seed(0)
    m = DoTPFN(tab_embed_dim=32, d_model=64, num_heads=4).eval()
    s_tab, s_doc = torch.randn(8, 32), torch.randn(8, 10, 128)
    s_y = torch.randint(0, 2, (8,))
    q_tab, q_doc = torch.randn(4, 32), torch.randn(4, 10, 128)
    with torch.no_grad():
        alone, _ = m(s_tab, s_doc, s_y, q_tab[:1], q_doc[:1])
        together, _ = m(s_tab, s_doc, s_y, q_tab, q_doc)
    assert torch.allclose(alone[0], together[0], atol=1e-5), (alone[0], together[0])


def test_legacy_gate_checkpoint_loads():
    """Old checkpoints stored the gate as `gate_linear`; it must still load."""
    import logging

    import torch
    from dotnet.models import DoTPFN_Parametric, load_strict_or_warn

    ref = DoTPFN_Parametric(tab_embed_dim=64, d_model=128)
    legacy = {}
    for k, v in ref.state_dict().items():
        legacy[{"gate.0.weight": "gate_linear.weight",
                "gate.0.bias": "gate_linear.bias"}.get(k, k)] = v
    assert "gate_linear.weight" in legacy

    fresh = DoTPFN_Parametric(tab_embed_dim=64, d_model=128)
    load_strict_or_warn(fresh, legacy, logging.getLogger("t"), "mm_fcn")
    assert torch.equal(fresh.gate[0].weight, ref.gate[0].weight)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\n{len(tests)} checks passed.")
