"""Stage 2 — train the image-only pooler and the mm_fcn multimodal model.

Two models are trained here:

  image   AttentionClassifier over ColQwen2 document tokens alone. Its CAP pooler
          is the pretrained document encoder that mm_fcn starts from, and the same
          checkpoint is what Grad-CAM attributions are taken through.

  mm_fcn  TabPFN tabular embeddings + the pooled document vector, combined by a
          learned per-instance gate, with a parametric FCN head.

`tabular` needs no training (TabPFN is refit per fold at inference time) and
`mm_icl` checkpoints come from the separate episodic-training experiment.

Cohort construction and the fold splits are imported from `inference`, so the
folds a model trains on are the same objects the evaluation scores it on -- there
is no second implementation that can drift.
"""

from __future__ import annotations

import copy
import os
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)

from . import inference as ev
from .models import AttentionClassifier, DoTPFN_Parametric

warnings.filterwarnings("ignore")

TRAINABLE = ("image", "mm_fcn")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    preds = (y_prob >= 0.5).astype(int)
    if len(np.unique(y_true)) < 2:
        # A degenerate validation fold cannot rank; report 0 so it never wins
        # model selection or an Optuna trial.
        return {"AUROC": 0.0, "AUPRC": 0.0, "Acc": accuracy_score(y_true, preds), "F1": 0.0}
    return {"AUROC": roc_auc_score(y_true, y_prob),
            "AUPRC": average_precision_score(y_true, y_prob),
            "Acc": accuracy_score(y_true, preds),
            "F1": f1_score(y_true, preds, zero_division=0)}


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _early_stopping_loop(model, train_loader, val_fn, optimizer, criterion,
                         epochs: int, patience: int, lambda_reg: float,
                         device, multimodal: bool):
    """Shared train loop. Returns (best_state, best_metrics).

    Selection is on validation AUROC; `lambda_reg` weights the attention-drift
    penalty that keeps a fine-tuned document pooler near its pretrained behaviour
    (it is exactly 0 when no frozen pooler is attached).
    """
    best_auroc, best_state, waited = -1.0, None, 0
    best_metrics = {"AUROC": 0.0, "AUPRC": 0.0, "Acc": 0.0, "F1": 0.0}

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            if multimodal:
                tab_b, doc_b, y_b = batch
                logits, reg = model(tab_b.to(device), doc_b.to(device))
                loss = criterion(logits, y_b.to(device)) + lambda_reg * reg
            else:
                doc_b, y_b = batch
                logits = model(doc_b.to(device))
                loss = criterion(logits, y_b.to(device))
            loss.backward()
            optimizer.step()

        m = val_fn(model)
        if m["AUROC"] > best_auroc:
            best_auroc, best_metrics, waited = m["AUROC"], m, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= patience:
                break

    return best_state, best_metrics


def _load_docs(df: pd.DataFrame) -> torch.Tensor:
    return ev._load_docs(df)


# ----------------------------------------------------------------------
# image-only
# ----------------------------------------------------------------------

def train_image_fold(train_df, val_df, label, hp, arch, device, epochs, patience):
    train_doc, val_doc = _load_docs(train_df), _load_docs(val_df)
    train_y = torch.tensor(train_df[label].values, dtype=torch.float32)
    val_y = torch.tensor(val_df[label].values, dtype=torch.float32)

    model = AttentionClassifier(embed_dim=arch.get("embed_dim", 128),
                                num_heads=arch.get("num_heads", 8)).to(device)

    train_loader = DataLoader(TensorDataset(train_doc, train_y),
                              batch_size=hp["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(val_doc, val_y),
                            batch_size=hp["batch_size"], shuffle=False)

    def val_fn(m):
        m.eval()
        probs, ys = [], []
        with torch.no_grad():
            for doc_b, y_b in val_loader:
                probs.extend(torch.sigmoid(m(doc_b.to(device))).cpu().numpy())
                ys.extend(y_b.numpy())
        return _metrics(np.array(ys), np.array(probs))

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                  weight_decay=hp["weight_decay"])
    return _early_stopping_loop(model, train_loader, val_fn, optimizer,
                                nn.BCEWithLogitsLoss(), epochs, patience,
                                0.0, device, multimodal=False)


# ----------------------------------------------------------------------
# mm_fcn
# ----------------------------------------------------------------------

def train_mm_fcn_fold(train_df, val_df, label, feature_cols, hp, device,
                      epochs, patience, cfg_eval, pretrained_ckpt=None):
    X_train, X_val = train_df[feature_cols].values, val_df[feature_cols].values
    y_train, y_val = train_df[label].values, val_df[label].values

    print(f"    fitting TabPFN prior on {len(X_train)} samples...")
    train_tab, val_tab = ev._tabpfn_embed(cfg_eval, X_train, y_train, X_val, device)

    train_doc, val_doc = _load_docs(train_df), _load_docs(val_df)
    train_y = torch.tensor(y_train, dtype=torch.float32)
    val_y = torch.tensor(y_val, dtype=torch.float32)

    model = DoTPFN_Parametric(
        tab_embed_dim=train_tab.shape[1],
        doc_input_dim=train_doc.size(-1),
        doc_embed_dim=128, doc_num_heads=8,
        d_model=hp["d_model"], dropout=hp["dropout"],
    ).to(device)

    # Transplant the pretrained document pooler and pin a frozen copy of it. The
    # pooler stays trainable; the frozen twin only supplies the drift reference,
    # so the document encoder can adapt without collapsing onto the tabular branch.
    lambda_reg = 0.0
    if pretrained_ckpt and os.path.exists(pretrained_ckpt):
        state = torch.load(pretrained_ckpt, map_location=device)
        mapped = {k.replace("pooler.", "doc_pooler."): v
                  for k, v in state.items() if k.startswith("pooler.")}
        if not mapped:
            print(f"    WARNING: {pretrained_ckpt} has no `pooler.*` keys; nothing transplanted.")
        else:
            model.load_state_dict(mapped, strict=False)
            print(f"    loaded {len(mapped)} pretrained pooler tensors")
            model.frozen_doc_pooler = copy.deepcopy(model.doc_pooler).eval()
            for p in model.frozen_doc_pooler.parameters():
                p.requires_grad = False
            lambda_reg = hp["lambda_reg"]
    elif pretrained_ckpt:
        print(f"    WARNING: pretrained weights not found at {pretrained_ckpt}; "
              f"training the pooler from scratch.")

    train_loader = DataLoader(TensorDataset(train_tab, train_doc, train_y),
                              batch_size=hp["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(val_tab, val_doc, val_y),
                            batch_size=hp["batch_size"], shuffle=False)

    def val_fn(m):
        m.eval()
        probs, ys = [], []
        with torch.no_grad():
            for tab_b, doc_b, y_b in val_loader:
                logits, _ = m(tab_b.to(device), doc_b.to(device))
                probs.extend(torch.sigmoid(logits).cpu().numpy())
                ys.extend(y_b.numpy())
        return _metrics(np.array(ys), np.array(probs))

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=hp["lr"], weight_decay=hp["weight_decay"])

    return _early_stopping_loop(model, train_loader, val_fn, optimizer,
                                nn.BCEWithLogitsLoss(), epochs, patience,
                                lambda_reg, device, multimodal=True)


# ----------------------------------------------------------------------
# cross-validation driver
# ----------------------------------------------------------------------

def _ckpt_name(target: str, label: str, fold: int) -> str:
    # Must match models.<target>.ckpt_template in config.yaml, which is what
    # inference and explain use to find these files.
    return (f"best_model_label_{label}_fold_{fold}.pt" if target == "image"
            else f"best_{label}_fold_{fold}.pt")


def cross_validate(target: str, df, label, cfg, cfg_eval, hp, save_dir=None):
    """Run the 5-fold CV for one (model, label). Returns per-fold metrics."""
    device = _device()
    t = cfg.train
    sub = ev.build_cohort(df, label, cfg_eval, apply_date_filter=True)
    if len(sub) < 10:
        print(f"  skipping {label}: only {len(sub)} usable rows")
        return []

    splits = ev.make_splits(sub, label, cfg_eval)
    arch = dict(cfg.models[target].get("arch", {}))
    fold_metrics = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        train_df, val_df = sub.iloc[tr_idx], sub.iloc[va_idx]
        if train_df[label].nunique() < 2:
            print(f"  fold {fold}: single-class training split, skipped")
            continue
        print(f"  --- fold {fold} (train={len(train_df)}, val={len(val_df)}) ---")

        if target == "image":
            state, metrics = train_image_fold(train_df, val_df, label, hp, arch,
                                              device, t.epochs, t.patience)
        else:
            pre = (os.path.join(t.pretrained_image_dir,
                                _ckpt_name("image", label, fold))
                   if t.get("pretrained_image_dir") else None)
            state, metrics = train_mm_fcn_fold(train_df, val_df, label,
                                               list(cfg.feature_cols), hp, device,
                                               t.epochs, t.patience, cfg_eval, pre)

        if state and save_dir:
            os.makedirs(save_dir, exist_ok=True)
            # frozen_doc_pooler is a training-only artefact; dropping it keeps the
            # checkpoint loadable by the inference model, which has no such attribute.
            clean = {k: v for k, v in state.items() if not k.startswith("frozen_doc_pooler.")}
            torch.save(clean, os.path.join(save_dir, _ckpt_name(target, label, fold)))

        fold_metrics.append(metrics)
        print(f"      AUROC {metrics['AUROC']:.4f} | AUPRC {metrics['AUPRC']:.4f} "
              f"| F1 {metrics['F1']:.4f}")

    return fold_metrics


# ----------------------------------------------------------------------
# Optuna
# ----------------------------------------------------------------------

def _suggest(trial, name, spec):
    kind = spec["type"]
    if kind == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    if kind == "loguniform":
        return trial.suggest_float(name, spec["low"], spec["high"], log=True)
    if kind == "uniform":
        return trial.suggest_float(name, spec["low"], spec["high"])
    if kind == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    raise SystemExit(f"unknown search-space type {kind!r} for {name!r}")


def tune(target: str, df, label, cfg, cfg_eval):
    """Optuna search scored on mean CV AUROC. Returns the best hyperparameters.

    No checkpoints are written during the search; the winning configuration is
    retrained afterwards by the caller, so tuning cannot leave half-tuned weights
    on disk.
    """
    import optuna

    t = cfg.train.tune
    base = dict(cfg.train.hparams)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        hp = dict(base)
        for name, spec in t.search_space.items():
            hp[name] = _suggest(trial, name, spec)
        metrics = cross_validate(target, df, label, cfg, cfg_eval, hp, save_dir=None)
        if not metrics:
            return 0.0
        return float(np.mean([m[t.metric] for m in metrics]))

    study = optuna.create_study(direction=t.direction,
                                sampler=optuna.samplers.TPESampler(seed=cfg.cohort.seed))
    study.optimize(objective, n_trials=t.n_trials)
    print(f"  best {t.metric}={study.best_value:.4f} with {study.best_params}")
    return {**base, **study.best_params}


# ----------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------

def run(cfg) -> None:
    from .config import to_eval_config

    cfg_eval = to_eval_config(cfg)
    t = cfg.train
    print(f"Device: {_device()}")

    bad = [m for m in t.targets if m not in TRAINABLE]
    if bad:
        raise SystemExit(
            f"train.targets contains {bad}; only {list(TRAINABLE)} have training code. "
            f"`tabular` needs none (TabPFN is refit at inference) and `mm_icl` "
            f"checkpoints come from the separate episodic-training experiment.")

    if not os.path.exists(cfg_eval.internal_csv):
        raise SystemExit(f"training CSV not found: {cfg_eval.internal_csv}\n"
                         f"Set paths.internal_csv in config.yaml (see README, 'Data contract').")
    df = pd.read_csv(cfg_eval.internal_csv)
    missing = [c for c in list(cfg.feature_cols) + ["embedding_file"] if c not in df.columns]
    if missing:
        raise SystemExit(f"{cfg_eval.internal_csv} is missing required column(s): {missing}")

    rows: List[dict] = []
    for target in t.targets:
        save_dir = os.path.join(t.save_dir, "image_only" if target == "image" else target)
        for label in t.labels:
            print(f"\n>>> {target} / {label}")
            if label not in df.columns:
                print(f"  skipping: no column {label!r} in {cfg_eval.internal_csv}")
                continue

            hp = dict(t.hparams)
            if t.tune.enabled:
                print(f"  Optuna: {t.tune.n_trials} trials")
                hp = tune(target, df, label, cfg, cfg_eval)

            metrics = cross_validate(target, df, label, cfg, cfg_eval, hp, save_dir)
            if not metrics:
                continue
            row = {"model": target, "label": label, "n_folds": len(metrics)}
            for k in ("AUROC", "AUPRC", "Acc", "F1"):
                vals = [m[k] for m in metrics]
                row[f"{k}_mean"], row[f"{k}_sd"] = float(np.mean(vals)), float(np.std(vals))
            row["hparams"] = str(hp)
            rows.append(row)
            print(f"  {target}/{label}: AUROC {row['AUROC_mean']:.4f} +/- {row['AUROC_sd']:.4f}")

    if not rows:
        print("\nNothing was trained.")
        return

    out = os.path.join(cfg.paths.outdir, "train_summary.csv")
    os.makedirs(cfg.paths.outdir, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nCheckpoints -> {t.save_dir}\nSummary     -> {out}")
