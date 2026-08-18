#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 4 — explainability for the DoTNet PAP-persistence study.

Every cohort rule, feature list, split, architecture and checkpoint path comes
from `dotnet.inference`, which reads them from config.yaml. Nothing about the
model or the data is restated here, so the explanation is guaranteed to describe
the same model the evaluation scored.

--------------------------------------------------------------------------
WHAT IT COMPUTES
--------------------------------------------------------------------------
The players in the cooperative game are the 26 tabular PSG variables plus ONE
extra player, `PSG_report`, standing for the whole document modality. Removing
that player replaces the patient's document embedding with a background
patient's, so its Shapley value answers "how much did the report itself
contribute to this prediction?" -- the quantity the manuscript reports.

  Stage 1   phi_i     KernelSHAP (or permutation) Shapley values over an
                      interventional background of B medoids drawn from the
                      fold-TRAINING split.
  Stage 1b  SII_ij    Pairwise Shapley interaction indices computed directly on
                      the model through the same coalition value function --
                      exactly on a reduced game of the top-k players, or by Monte
                      Carlo on the full player set. A tree surrogate is available
                      as an optional cross-check that always reports its fidelity.
            Phi_ij    TreeSHAP convention: Phi_ij = SII_ij/2 off-diagonal and
                      Phi_ii = phi_i - sum_{j!=i} Phi_ij, so rows sum to phi_i.
  Stage 2   CAM       Grad-CAM and native pooler attention over the PSG report
                      image, taken through the image-only proxy so the map is
                      identical for both decoders. (This replaces the standalone
                      plot_saliency.py, which computed the same overlay.)

--------------------------------------------------------------------------
SELF-CHECKS (all run by default; written to explain_selfcheck*.csv)
--------------------------------------------------------------------------
  1. cache_parity     probabilities recomputed here vs the cached predictions in
                      <outdir>/predictions/. This is the check that proves the
                      wiring matches the numbers in the manuscript.
  2. icl_fastpath     the cached-support ICL path vs the reference forward().
  3. efficiency       sum(phi) + v(empty) vs f(x) for every explained patient.
  4. reduced_vs_full  Spearman between reduced-game phi and Stage-1 phi.
  5. sii_rowsum       sum_j Phi_ij vs phi_i.
  6. sii_math         exact + MC estimators against an analytic bilinear game
                      (runs under --self-test; no data or GPU needed).

--------------------------------------------------------------------------
COST
--------------------------------------------------------------------------
Cost scales as (patients x nsamples x B) model evaluations, and the exact
interaction game adds 2^top_k per patient. Always dry-run first:

    python -m dotnet explain --dry-run

Long runs are resumable (`explain.resume`) and shardable across GPUs
(`explain.shard` / `explain.n_shards`); each shard writes to partial/ and a final
un-sharded run pools them, adds interactions and draws the figures.

Nothing is retrained and no design decision changes: this recomputes
explanations from the frozen checkpoints and the existing cohort definition.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOC_PLAYER = "PSG_report"


# ======================================================================
# 0.  THE EVALUATION MODULE  (single source of truth)
# ======================================================================

# FEATURE_COLS, HORIZONS, Config (paths, tabpfn_ckpt, date filter, seed,
# n_splits, model_registry), build_cohort, make_splits, _build_torch_modules,
# _tabpfn_embed, _load_docs, _load_strict_or_warn and _construct_filtered are all
# read from here. `ev` is kept as the name so every reference below reads as an
# explicit "this comes from the evaluation stage".
from . import inference as ev

# ======================================================================
# 1.  CONFIG  (explainability-only knobs; everything else is inherited)
# ======================================================================

@dataclass
class ExplainConfig:
    # --- what to explain ---
    model: str = "mm_fcn"                 # mm_fcn | mm_icl
    horizon: str = "5yr"
    folds: List[int] = field(default_factory=lambda: [0])   # [0..4]; all five => full OOF cohort
    cohort: str = "internal"              # internal | external

    # --- value function ---
    output_scale: str = "probability"     # probability | logit
    n_background: int = 10                # B medoids of the fold-training split; 0 => ALL of it
    logit_clip: float = 1e-6

    # --- Stage 1 (Shapley values) ---
    stage1_method: str = "kernel"         # kernel | permutation
    nsamples: int = 512                   # KernelSHAP coalitions per patient
    stage1_replicates: int = 1            # independent re-runs; >1 gives a per-feature MC SD
    global_n: int = 50                    # patients in the global figure; 0 => EVERY patient
    patient_index: Optional[int] = None   # explain one specific row of the query set

    # --- Stage 1b (interactions) ---
    interaction_mode: str = "exact"       # exact | mc | none
    top_k: int = 8                        # tabular players kept in the reduced exact game
    interaction_n: int = 20               # patients averaged for the interaction matrix; 0 => all
    mc_samples: int = 32
    mc_top_k: int = 12
    tree_proxy: bool = False

    # --- Stage 2 (document saliency) ---
    cam: bool = False
    cam_prefix_tokens: int = 4            # tokens before the image grid in the ColQwen2 sequence
    cam_threshold: float = 0.25
    image_dir_from: str = "embedding_files"
    image_dir_to: str = "images"

    # --- runtime ---
    batch_size: int = 128
    embed_chunk: int = 512
    cache_max: int = 4_000_000            # per-patient coalition-cache ceiling (memory guard)
    shard: int = 0                        # this worker's index
    n_shards: int = 1                     # total workers; patients are split round-robin
    resume: bool = True                   # skip patients already written to partial/
    dry_run: bool = False                 # print the evaluation budget and exit
    max_evals: int = -1                   # per-patient guard; -1 = auto, 0 = disabled
    seed: Optional[int] = None            # None -> inherit cfg.seed from the eval script
    outdir: Optional[str] = None          # None -> <eval outdir>/explain
    verify_against_cache: bool = True


# ======================================================================
# 2.  SHAPLEY / INTERACTION MATH  (pure numpy; unit-tested by --self-test)
# ======================================================================

def shapley_weights(m: int) -> np.ndarray:
    return np.array([math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
                     for s in range(m)], dtype=np.float64)


def interaction_weights(m: int) -> np.ndarray:
    return np.array([math.factorial(s) * math.factorial(m - s - 2) / math.factorial(m - 1)
                     for s in range(m - 1)], dtype=np.float64)


def shapley_from_coalition_values(v: np.ndarray, m: int) -> np.ndarray:
    """Exact Shapley values from the full 2^m coalition-value table (bitmask-indexed)."""
    phi = np.zeros(m)
    w = shapley_weights(m)
    masks = np.arange(1 << m)
    popcnt = np.array([bin(k).count("1") for k in masks])
    for i in range(m):
        bit = 1 << i
        without = masks[(masks & bit) == 0]
        phi[i] = np.sum(w[popcnt[without]] * (v[without | bit] - v[without]))
    return phi


def sii_from_coalition_values(v: np.ndarray, m: int) -> np.ndarray:
    """Exact pairwise Shapley interaction index from the full coalition-value table."""
    sii = np.zeros((m, m))
    w = interaction_weights(m)
    masks = np.arange(1 << m)
    popcnt = np.array([bin(k).count("1") for k in masks])
    for i in range(m):
        for j in range(i + 1, m):
            bi, bj = 1 << i, 1 << j
            sel = masks[((masks & bi) == 0) & ((masks & bj) == 0)]
            d = v[sel | bi | bj] - v[sel | bi] - v[sel | bj] + v[sel]
            val = float(np.sum(w[popcnt[sel]] * d))
            sii[i, j] = sii[j, i] = val
    return sii


def treeshap_convention(sii: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Phi_ij = SII_ij/2 off-diagonal; diagonal absorbs the remainder so rows sum to phi."""
    Phi = sii / 2.0
    np.fill_diagonal(Phi, 0.0)
    np.fill_diagonal(Phi, phi - Phi.sum(axis=1))
    return Phi


def interaction_share(Phi: np.ndarray) -> float:
    """Off-diagonal mass / total mass. Near 0 => the model is additive in these players."""
    off = np.abs(Phi).sum() - np.abs(np.diag(Phi)).sum()
    tot = np.abs(Phi).sum()
    return float(off / tot) if tot > 0 else float("nan")


# ======================================================================
# 3.  COALITION VALUE FUNCTION  (masking + caching + batching)
# ======================================================================

class CoalitionGame:
    """Turns a fitted DoTNet model into v(S) over 26 tabular players + 1 document player.

    Encoding used everywhere (including for shap.KernelExplainer):
        z[:, :n_feat]  = tabular values
        z[:,  n_feat]  = document reference id;  -1 => the query patient's own PSG
                         report,  b >= 0 => background patient b's report.
    KernelSHAP substitutes background rows for masked-out columns, so the document
    column behaves exactly like any other feature and needs no special casing.
    """

    def __init__(self, predict_rows, feature_names: List[str], background_z: np.ndarray,
                 output_scale: str, logit_clip: float, log: logging.Logger,
                 max_evals: int):
        self.predict_rows = predict_rows                  # (X_tab, doc_ids) -> prob
        self.feature_names = list(feature_names) + [DOC_PLAYER]
        self.n_feat = len(feature_names)
        self.m = self.n_feat + 1
        self.background_z = np.asarray(background_z, dtype=np.float64)
        self.B = self.background_z.shape[0]
        self.output_scale = output_scale
        self.logit_clip = logit_clip
        self.log = log
        # max_evals guards against a runaway CONFIG (one patient costing far more
        # than planned), not against a long-but-correct run. It is therefore
        # per-patient and reset by new_patient(); the whole-run total is bounded by
        # the budget report instead, which you can inspect with --dry-run.
        self.max_evals = max_evals
        self.n_evals = 0            # cumulative, for reporting
        self.n_evals_patient = 0    # reset per patient, for the guard
        self.cache_max = 4_000_000
        self._cache: Dict[bytes, float] = {}
        self.n_cache_clears = 0

    def new_patient(self):
        """Coalition values are patient-specific: the cache cannot be reused across
        patients and would otherwise grow without bound over a full-cohort run.
        This also resets the per-patient evaluation guard."""
        self._cache.clear()
        self.n_evals_patient = 0

    # ---- scale ----
    def _to_scale(self, p: np.ndarray) -> np.ndarray:
        if self.output_scale == "logit":
            p = np.clip(p, self.logit_clip, 1.0 - self.logit_clip)
            return np.log(p / (1.0 - p))
        return p

    # ---- the callable KernelSHAP sees ----
    def __call__(self, Z: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        keys = [row.tobytes() for row in Z]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        if todo:
            if len(self._cache) > self.cache_max:
                # Hard memory ceiling. Dropping the cache only costs recomputation.
                self._cache.clear()
                self.n_cache_clears += 1
                self.log.warning("coalition cache exceeded %d entries; cleared (%d so far). "
                                 "Raise --cache-max if RAM allows.",
                                 self.cache_max, self.n_cache_clears)
            self.n_evals += len(todo)
            self.n_evals_patient += len(todo)
            if self.max_evals > 0 and self.n_evals_patient > self.max_evals:
                raise RuntimeError(
                    f"per-patient evaluation guard tripped: {self.n_evals_patient:,} model "
                    f"evaluations for a single patient exceeds --max-evals "
                    f"({self.max_evals:,}).\nThis guard catches a runaway configuration, not a "
                    "long run: it resets between patients. If the settings are intended, raise "
                    "--max-evals (or set 0 to disable); otherwise lower --nsamples / "
                    "--n-background / --top-k / --mc-samples.")
            sub = Z[todo]
            probs = self.predict_rows(sub[:, :self.n_feat],
                                      np.rint(sub[:, self.n_feat]).astype(int))
            vals = self._to_scale(np.asarray(probs, dtype=np.float64))
            for idx, val in zip(todo, vals):
                self._cache[keys[idx]] = float(val)
        return np.array([self._cache[k] for k in keys], dtype=np.float64)

    # ---- coalition helper: build z rows for a set of bitmasks over selected players ----
    def coalition_values(self, query_z: np.ndarray, players: Sequence[int],
                         masks: Sequence[int]) -> np.ndarray:
        """v(S) for each bitmask over `players`; non-selected players stay at background.

        Returns an array aligned with `masks`, each entry averaged over the B
        background rows (the interventional expectation).
        """
        players = list(players)
        rows = np.empty((len(masks) * self.B, self.m), dtype=np.float64)
        for a, mask in enumerate(masks):
            block = self.background_z.copy()                    # (B, m) all-background
            for bit, p in enumerate(players):
                if mask & (1 << bit):
                    block[:, p] = query_z[p]
            rows[a * self.B:(a + 1) * self.B] = block
        vals = self(rows).reshape(len(masks), self.B)
        return vals.mean(axis=1)


# ======================================================================
# 4.  MODEL WIRING  (built from the evaluation script's own modules)
# ======================================================================

class TabEmbedder:
    """TabPFN query embeddings with row-level caching.

    The evaluation script re-fits TabPFNEmbedding on every call; the fitted object
    is a deterministic function of (X_supp, y_supp, tabpfn_ckpt, seed), so fitting
    it once here and reusing it is numerically identical and orders of magnitude
    cheaper.  cache_parity in the self-check confirms this empirically.
    """

    def __init__(self, ev, cfg, X_supp, y_supp, device, chunk: int, log):
        import torch
        from tabpfn_extensions import TabPFNClassifier
        from tabpfn_extensions.embedding import TabPFNEmbedding
        self.ev, self.cfg, self.device, self.chunk, self.log = ev, cfg, device, chunk, log
        self.X_supp = np.asarray(X_supp, dtype=np.float64)
        self.y_supp = np.asarray(y_supp)
        clf = ev._construct_filtered(TabPFNClassifier, n_estimators=1, device=device,
                                     model_path=cfg.tabpfn_ckpt, random_state=cfg.seed)
        clf.fit(self.X_supp, self.y_supp)
        self.emb = ev._construct_filtered(TabPFNEmbedding, tabpfn_clf=clf, n_fold=5,
                                          random_state=cfg.seed)
        self.emb.fit(self.X_supp, self.y_supp)
        self._cache: Dict[bytes, np.ndarray] = {}
        self._pinned: Dict[bytes, np.ndarray] = {}   # background rows: reused by every patient
        self.dim: Optional[int] = None
        self._support_emb = None
        self.n_embedded = 0

    def _raw(self, X: np.ndarray, source: str):
        arr = self.emb.get_embeddings(self.X_supp, self.y_supp, X, data_source=source)
        t = self.ev._squeeze_emb(arr)
        if t.dim() == 3:
            # Some tabpfn_extensions versions return (n_fold, n, d); average the folds and say so.
            self.log.warning("TabPFN embeddings returned rank-3 %s; averaging axis 0.", tuple(t.shape))
            t = t.mean(dim=0)
        if t.shape[0] != X.shape[0]:
            raise RuntimeError(f"embedding row count {t.shape[0]} != input {X.shape[0]}")
        return t

    def support(self):
        if self._support_emb is None:
            self._support_emb = self._raw(self.X_supp, "train")
            self.dim = int(self._support_emb.shape[1])
        return self._support_emb

    def pin(self, X: np.ndarray):
        """Embed and permanently retain these rows (the background bank)."""
        self.query(X)
        for r in np.asarray(X, dtype=np.float64):
            k = r.tobytes()
            if k in self._cache:
                self._pinned[k] = self._cache[k]

    def new_patient(self, cache_max: int):
        """Drop per-patient rows, keep the pinned background."""
        if len(self._cache) > cache_max:
            self._cache = dict(self._pinned)

    def query(self, X: np.ndarray):
        import torch
        X = np.asarray(X, dtype=np.float64)
        keys = [r.tobytes() for r in X]
        seen, miss = set(), []
        for i, k in enumerate(keys):
            if k not in self._cache and k not in self._pinned and k not in seen:
                seen.add(k); miss.append(i)
        if miss:
            Xm = X[miss]
            outs = []
            for st in range(0, len(Xm), self.chunk):
                outs.append(self._raw(Xm[st:st + self.chunk], "test").cpu().numpy())
            outs = np.concatenate(outs, axis=0)
            self.dim = int(outs.shape[1])
            self.n_embedded += len(outs)
            for i, row_i in enumerate(miss):
                self._cache[keys[row_i]] = outs[i]
        get = lambda k: self._pinned[k] if k in self._pinned else self._cache[k]
        return torch.tensor(np.stack([get(k) for k in keys]), dtype=torch.float32)


class DocBank:
    """Query + background document embeddings, indexed by the doc column of z."""

    def __init__(self, query_docs, background_docs, device):
        self.query_docs = query_docs            # (Nq, T, D) or None
        self.bg = background_docs.to(device)    # (B, T, D)
        self.device = device
        self.active_query = None                # (T, D) of the patient being explained

    def as_bank(self, docs_tensor):
        """Temporarily treat `docs_tensor` as the indexed bank (used when we want to
        score real patients with their own reports rather than run the SHAP game)."""
        bank = self

        class _Ctx:
            def __enter__(self_inner):
                self_inner.saved = bank.bg
                bank.bg = docs_tensor.to(bank.device)
                return bank

            def __exit__(self_inner, *exc):
                bank.bg = self_inner.saved
                return False

        return _Ctx()

    def gather(self, doc_ids: np.ndarray):
        import torch
        docs = []
        for d in doc_ids:
            if d < 0:
                if self.active_query is None:
                    raise RuntimeError("no active query document set")
                docs.append(self.active_query)
            else:
                docs.append(self.bg[int(d)])
        return torch.stack(docs).to(self.device)


def build_predict_fn(ev, cfg, xcfg, model_name, spec, supp_df, label, fold,
                     tab_embedder: TabEmbedder, docs: DocBank, device, log):
    """Return predict_rows(X_tab, doc_ids) -> probabilities, plus the loaded model."""
    import torch

    mods = ev._build_torch_modules()
    ckpt = os.path.join(spec.ckpt_dir, spec.ckpt_template.format(label=label, fold=fold))
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"[{model_name}] checkpoint not found: {ckpt}")
    state = torch.load(ckpt, map_location=device)

    probe_doc = docs.bg[:1]
    tab_dim = tab_embedder.query(np.asarray(supp_df[ev.FEATURE_COLS].values[:1],
                                            dtype=np.float64)).shape[1]

    if model_name == "mm_fcn":
        d_model = _resolve_d_model(state, "tab_proj.0.weight", spec, log, "mm_fcn")
        model = mods["DoTPFN_Parametric"](
            tab_embed_dim=tab_dim, doc_input_dim=probe_doc.size(-1),
            doc_embed_dim=spec.arch["doc_embed_dim"], doc_num_heads=spec.arch["doc_num_heads"],
            d_model=d_model, dropout=spec.arch["dropout"]).to(device)
        ev._load_strict_or_warn(model, state, log, "mm_fcn")
        model.eval()

        def predict_rows(X_tab, doc_ids):
            out = []
            bs = xcfg.batch_size
            tab_all = tab_embedder.query(X_tab)
            for s in range(0, len(X_tab), bs):
                tb = tab_all[s:s + bs].to(device)
                db = docs.gather(doc_ids[s:s + bs])
                with torch.no_grad():
                    logits, _ = model(tb, db)
                    out.append(torch.sigmoid(logits).float().cpu().numpy())
            return np.concatenate(out) if out else np.array([])

        return predict_rows, model, None

    if model_name == "mm_icl":
        d_model = _resolve_d_model(state, "tab_proj.weight", spec, log, "mm_icl")
        model = mods["DoTPFN"](
            tab_embed_dim=tab_dim, doc_input_dim=probe_doc.size(-1),
            doc_embed_dim=spec.arch["doc_embed_dim"], doc_num_heads=spec.arch["doc_num_heads"],
            d_model=d_model, num_heads=spec.arch["num_heads"],
            dropout=spec.arch["dropout"]).to(device)
        ev._load_strict_or_warn(model, state, log, "mm_icl")
        model.eval()

        supp_tab = tab_embedder.support().to(device)
        supp_doc = ev._load_docs(supp_df).to(device)
        supp_y = torch.tensor(supp_df[label].values, dtype=torch.float32, device=device)

        # ---- support-side quantities are query-independent: compute once ----
        with torch.no_grad():
            supp_embs, supp_tab_proj = model.forward_features(supp_tab, supp_doc)
            supp_mu = supp_tab_proj.mean(dim=0, keepdim=True)
            supp_var = supp_tab_proj.var(dim=0, keepdim=True) + 1e-8
        supp_embs_b = supp_embs.unsqueeze(0)
        supp_y_b = supp_y.unsqueeze(0)

        def predict_rows(X_tab, doc_ids):
            out = []
            bs = xcfg.batch_size
            tab_all = tab_embedder.query(X_tab)
            for s in range(0, len(X_tab), bs):
                q_tab = tab_all[s:s + bs].to(device)
                q_doc = docs.gather(doc_ids[s:s + bs])
                with torch.no_grad():
                    q_tab_proj = model.tab_proj(q_tab)
                    sq = ((q_tab_proj - supp_mu) ** 2) / supp_var
                    coeff = torch.exp(-0.5 * sq.mean(dim=-1, keepdim=True)
                                      / (model.dist_temp ** 2 + 1e-8))
                    q_embs, _ = model.forward_features(q_tab, q_doc, tab_dist_coeff=coeff)
                    logits = model.decoder(supp_embs_b, supp_y_b, q_embs.unsqueeze(0)).squeeze(0)
                    out.append(torch.sigmoid(logits).float().cpu().numpy())
            return np.concatenate(out) if out else np.array([])

        def reference_forward(X_tab, doc_ids):
            """Untouched model.forward(), for the icl_fastpath self-check."""
            tab_all = tab_embedder.query(X_tab).to(device)
            q_doc = docs.gather(doc_ids)
            with torch.no_grad():
                out = model(supp_tab, supp_doc, supp_y, tab_all, q_doc)
                logits = out[0] if isinstance(out, tuple) else out
                return torch.sigmoid(logits).float().cpu().numpy()

        return predict_rows, model, reference_forward

    raise ValueError(f"--model must be mm_fcn or mm_icl (got {model_name}); "
                     "tabular-only and image-only need no multimodal game.")


def _resolve_d_model(state, key, spec, log, name) -> int:
    cfg_d = int(spec.arch["d_model"])
    w = state.get(key) if hasattr(state, "get") else None
    if w is not None and hasattr(w, "shape"):
        ckpt_d = int(w.shape[0])
        if ckpt_d != cfg_d:
            log.warning("[%s] checkpoint d_model=%d (from %s) overrides configured %d",
                        name, ckpt_d, key, cfg_d)
        return ckpt_d
    return cfg_d


# ======================================================================
# 5.  BACKGROUND SELECTION
# ======================================================================

def medoid_background(ev, train_df, B: int, seed: int, log):
    """B medoids of the fold-training split: real patients, so tabular row and PSG
    report stay paired and on-manifold (shap.kmeans centroids have no document).

    B == 0 uses the ENTIRE fold-training split, which removes the medoid
    approximation from the interventional expectation altogether — v(S) becomes the
    exact empirical mean over the training distribution rather than a B-point
    summary of it. Cost scales linearly in B, so this is only sensible for a small
    number of patients (see the budget report)."""
    from sklearn.cluster import KMeans
    if int(B) == 0:
        log.info("Background: the FULL fold-training split (n=%d) — exact interventional "
                 "expectation, no medoid approximation.", len(train_df))
        return train_df.reset_index(drop=True), list(range(len(train_df)))
    X = np.asarray(train_df[ev.FEATURE_COLS].values, dtype=np.float64)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med[None, :], X)          # column-wise median fill
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-9
    Z = (Xf - mu) / sd
    B = int(min(B, len(train_df)))
    km = KMeans(n_clusters=B, n_init=10, random_state=seed).fit(Z)
    idx = []
    for c in range(B):
        members = np.where(km.labels_ == c)[0]
        if len(members) == 0:
            continue
        d = np.linalg.norm(Z[members] - km.cluster_centers_[c], axis=1)
        idx.append(int(members[int(np.argmin(d))]))
    idx = sorted(set(idx))
    log.info("Background: %d medoids of the fold-training split (n=%d).", len(idx), len(train_df))
    return train_df.iloc[idx].reset_index(drop=True), idx


# ======================================================================
# 6.  STAGE 1 — SHAPLEY VALUES
# ======================================================================

def stage1_shap_replicated(game: CoalitionGame, query_z: np.ndarray,
                           xcfg: ExplainConfig, log, seed0: int):
    """Run stage 1 R times with independent sampling seeds.

    KernelSHAP at nsamples << 2^27 carries Monte-Carlo error that no single run
    reveals. Averaging R replicates cuts that error by sqrt(R), and the across-
    replicate SD is a direct, per-feature convergence diagnostic: if the SD is an
    appreciable fraction of |phi|, the feature's rank is not yet resolved and
    nsamples must go up. With R == 1 the SD is reported as NaN.
    """
    phis, bases = [], []
    for r in range(max(1, xcfg.stage1_replicates)):
        np.random.seed((seed0 + 9973 * r) % (2 ** 31 - 1))
        phi, base = stage1_shap(game, query_z, xcfg, log)
        phis.append(phi); bases.append(base)
    P = np.asarray(phis)
    sd = P.std(axis=0, ddof=1) if len(P) > 1 else np.full(P.shape[1], np.nan)
    return P.mean(axis=0), float(np.mean(bases)), sd


def stage1_shap(game: CoalitionGame, query_z: np.ndarray, xcfg: ExplainConfig, log):
    """KernelSHAP (or PermutationExplainer) over all 27 players for one patient."""
    import shap
    bg = game.background_z
    if xcfg.stage1_method == "permutation":
        expl = shap.PermutationExplainer(game, bg, feature_names=game.feature_names)
        sv = expl(query_z.reshape(1, -1), max_evals=max(2 * game.m + 1, xcfg.nsamples))
        phi = np.asarray(sv.values).reshape(-1)
        base = float(np.asarray(sv.base_values).reshape(-1)[0])
        return phi, base
    expl = shap.KernelExplainer(game, bg)
    # l1_reg=0 is deliberate: shap's default ("auto" -> num_features(10)) drops players,
    # which silently breaks the efficiency property and the reduced-game comparison below.
    phi = np.asarray(expl.shap_values(query_z.reshape(1, -1), nsamples=xcfg.nsamples,
                                      l1_reg=0.0, silent=True)).reshape(-1)
    base = float(np.asarray(expl.expected_value).reshape(-1)[0])
    return phi, base


# ======================================================================
# 7.  STAGE 1b — INTERACTION INDICES
# ======================================================================

def exact_sii_reduced(game: CoalitionGame, query_z: np.ndarray, players: Sequence[int]):
    """Enumerate all 2^m coalitions of the selected players -> exact phi and SII."""
    m = len(players)
    masks = list(range(1 << m))
    v = game.coalition_values(query_z, players, masks)
    phi = shapley_from_coalition_values(v, m)
    sii = sii_from_coalition_values(v, m)
    Phi = treeshap_convention(sii, phi)
    return dict(players=list(players), phi=phi, sii=sii, Phi=Phi,
                v_empty=float(v[0]), v_full=float(v[-1]))


def mc_sii_full(game: CoalitionGame, query_z: np.ndarray, pair_players: Sequence[int],
                n_samples: int, rng, log):
    """Unbiased MC estimate of SII over the FULL player set, for the given pairs.

    |S| ~ U{0..m-2}, then S uniform among subsets of that size of N\\{i,j}; the mean
    of the second difference is then exactly SII_ij (see module docstring).
    """
    m_full = game.m
    pair_players = list(pair_players)
    P = len(pair_players)
    sii = np.zeros((P, P))
    se = np.zeros((P, P))
    others_all = np.arange(m_full)
    for a in range(P):
        for b in range(a + 1, P):
            i, j = pair_players[a], pair_players[b]
            others = others_all[(others_all != i) & (others_all != j)]
            batch_sets = []
            for _ in range(n_samples):
                s = int(rng.integers(0, m_full - 1))
                S = rng.choice(others, size=s, replace=False) if s else np.array([], dtype=int)
                batch_sets.append(S)
            # evaluate the four coalitions per draw in one call
            rows, meta = [], []
            for t, S in enumerate(batch_sets):
                for which in range(4):
                    extra = {0: (i, j), 1: (i,), 2: (j,), 3: ()}[which]
                    block = game.background_z.copy()
                    for p in list(S) + list(extra):
                        block[:, p] = query_z[p]
                    rows.append(block)
                    meta.append((t, which))
            vals = game(np.concatenate(rows, axis=0)).reshape(len(meta), game.B).mean(axis=1)
            acc = np.zeros((n_samples, 4))
            for (t, which), val in zip(meta, vals):
                acc[t, which] = val
            draws = acc[:, 0] - acc[:, 1] - acc[:, 2] + acc[:, 3]
            sii[a, b] = sii[b, a] = float(draws.mean())
            se[a, b] = se[b, a] = float(draws.std(ddof=1) / np.sqrt(n_samples)) if n_samples > 1 else np.nan
    return sii, se


def tree_proxy_interactions(ev, xcfg, df_query, doc_score, y_model_logit, log):
    """Global interaction cross-check on a surrogate. Reports fidelity — read it first."""
    from sklearn.model_selection import train_test_split
    from scipy.stats import spearmanr
    X = np.asarray(df_query[ev.FEATURE_COLS].values, dtype=np.float64)
    X = np.column_stack([X, np.asarray(doc_score, dtype=np.float64)])
    names = list(ev.FEATURE_COLS) + [DOC_PLAYER]
    y = np.asarray(y_model_logit, dtype=np.float64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)

    model = None
    try:
        import xgboost as xgb
        model = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                 random_state=0, n_jobs=4)
    except Exception:
        from sklearn.ensemble import GradientBoostingRegressor
        log.warning("xgboost unavailable; falling back to sklearn GradientBoostingRegressor.")
        model = GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                          learning_rate=0.05, random_state=0)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    ss_res = float(np.sum((yte - pred) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rho = float(spearmanr(yte, pred).statistic)
    log.info("Tree surrogate fidelity to the real model: R2=%.3f  Spearman=%.3f", r2, rho)
    if r2 < 0.8:
        log.warning("Surrogate fidelity is low (R2=%.3f). Treat its interactions as "
                    "descriptive only; the exact/MC results against the real model stand.", r2)

    import shap
    te = shap.TreeExplainer(model)
    inter = te.shap_interaction_values(X)          # (n, p, p)
    return dict(names=names, interaction=np.asarray(inter), fidelity_r2=r2,
                fidelity_spearman=rho)


def budget_report(xcfg: ExplainConfig, n_patients: int, n_inter: int, B: int,
                  n_folds: int, log) -> dict:
    """Count the evaluations the run will need, before spending any of them."""
    from math import comb
    s1 = xcfg.nsamples * B * max(1, xcfg.stage1_replicates)
    if xcfg.interaction_mode == "exact":
        it = (2 ** (xcfg.top_k + 1)) * B
    elif xcfg.interaction_mode == "mc":
        it = 4 * comb(xcfg.mc_top_k, 2) * xcfg.mc_samples * B
    else:
        it = 0
    total = (s1 * n_patients + it * n_inter) * n_folds
    rep = dict(n_folds=n_folds, n_patients_per_fold=n_patients,
               n_interaction_patients_per_fold=n_inter, background_B=B,
               stage1_evals_per_patient=s1, interaction_evals_per_patient=it,
               total_evals=total, approx_tabpfn_rows=total // 2)
    log.info("BUDGET  folds=%d  patients/fold=%d  B=%d", n_folds, n_patients, B)
    log.info("BUDGET  stage1 = %s evals/patient (nsamples=%d x B=%d x R=%d)",
             f"{s1:,}", xcfg.nsamples, B, max(1, xcfg.stage1_replicates))
    if it:
        log.info("BUDGET  interactions (%s) = %s evals/patient",
                 xcfg.interaction_mode, f"{it:,}")
    log.info("BUDGET  TOTAL = %s model evaluations (~%s TabPFN embeddings)",
             f"{total:,}", f"{total // 2:,}")
    log.info("BUDGET  multiply by your calibrate-stage sec/eval for wall-clock.")
    return rep


# ======================================================================
# 8.  STAGE 2 — DOCUMENT SALIENCY FROM THE IMAGE-ONLY PROXY
# ======================================================================

def stage2_document_saliency(ev, cfg, xcfg, label, fold, doc_emb, image_path, outstem, log):
    """CAM + native pooler attention from the image-only proxy (AttentionClassifier).

    The study's stated procedure takes CAM from the image proxy rather than through
    the ICL decoder, so the map is identical for both decoders.
    """
    import torch
    from PIL import Image
    import cv2
    from colpali_engine.models import ColQwen2Processor

    spec = cfg.model_registry["image"]
    ckpt = os.path.join(spec.ckpt_dir, spec.ckpt_template.format(label=label, fold=fold))
    if not os.path.exists(ckpt):
        log.warning("[cam] image proxy checkpoint missing: %s — skipping Stage 2.", ckpt)
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mods = ev._build_torch_modules()
    model = mods["AttentionClassifier"](embed_dim=spec.arch["embed_dim"],
                                        num_heads=spec.arch["num_heads"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    image = Image.open(image_path).convert("RGB")
    proc = ColQwen2Processor.from_pretrained("vidore/colqwen2-v0.1")
    batch = proc.process_images([image])
    if not hasattr(batch, "image_grid_thw"):
        raise ValueError("processor returned no image_grid_thw; cannot map tokens to pixels")
    vit_h, vit_w = int(batch.image_grid_thw[0][1]), int(batch.image_grid_thw[0][2])
    gh, gw = vit_h // 2, vit_w // 2
    n_img_tokens = gh * gw

    x = doc_emb.clone().detach().unsqueeze(0).to(device, dtype=torch.float32)
    x.requires_grad_(True)
    model.zero_grad()
    logit = model(x)
    logit.sum().backward()
    grads = x.grad.squeeze(0)
    acts = x.detach().squeeze(0)
    cam = torch.relu(torch.matmul(acts, grads.mean(dim=0)))

    with torch.no_grad():
        _, attn = model.pooler(doc_emb.unsqueeze(0).to(device, dtype=torch.float32),
                               return_attn=True)
        attn_map = attn.squeeze(0).squeeze(0)      # (T,)

    n_tok = cam.shape[0]
    start = xcfg.cam_prefix_tokens
    if start + n_img_tokens > n_tok:
        start = n_tok - n_img_tokens
    log.info("[cam] tokens=%d grid=%dx%d image_tokens=%d start=%d "
             "(verify against the embedding-extraction script)",
             n_tok, gh, gw, n_img_tokens, start)
    if start < 0:
        log.error("[cam] embedding has fewer tokens (%d) than the image grid (%d); skipping.",
                  n_tok, n_img_tokens)
        return None

    panels = {}
    for name, vec in (("gradcam", cam), ("pooler_attention", attn_map)):
        v = vec.detach().cpu().numpy()[start:start + n_img_tokens]
        if v.max() > v.min():
            v = (v - v.min()) / (v.max() - v.min())
        panels[name] = v.reshape(gh, gw)

    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    H, W, _ = img_cv.shape
    fig, axes = plt.subplots(1, 3, figsize=(21, 8))
    axes[0].imshow(image); axes[0].set_title("PSG report"); axes[0].axis("off")
    for ax, (name, grid) in zip(axes[1:], panels.items()):
        res = cv2.resize(grid, (W, H), interpolation=cv2.INTER_CUBIC)
        res = np.where(res < xcfg.cam_threshold, 0.0, res)
        heat = cv2.applyColorMap(np.uint8(255 * res), cv2.COLORMAP_JET)
        blended = cv2.addWeighted(img_cv, 0.5, heat, 0.5, 0)
        shown = np.where((res > 0)[..., None], blended, img_cv)
        ax.imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Image proxy — {name}")
        ax.axis("off")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{outstem}.{ext}", bbox_inches="tight", dpi=300)
    plt.close()
    np.savez(f"{outstem}.npz", **panels, grid_h=gh, grid_w=gw, start_token=start)
    log.info("[cam] wrote %s.{png,pdf,npz}", outstem)
    return panels


# ======================================================================
# 9.  FIGURES
# ======================================================================

def fig_local_waterfall(phi, base, query_z, names, path, title):
    import shap
    exp = shap.Explanation(values=np.asarray(phi), base_values=float(base),
                           data=np.asarray(query_z), feature_names=list(names))
    plt.figure(figsize=(10, 8))
    shap.plots.waterfall(exp, max_display=15, show=False)
    plt.title(title, fontsize=10)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{path}.{ext}", bbox_inches="tight", dpi=300)
    plt.close()


def fig_global_bar_and_beeswarm(PHI, Zq, names, stem, scale_label):
    import shap
    order = np.argsort(-np.abs(PHI).mean(axis=0))[:20]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(order))[::-1], np.abs(PHI).mean(axis=0)[order],
            color=["#c44e52" if names[i] == DOC_PLAYER else "#4c72b0" for i in order])
    ax.set_yticks(range(len(order))[::-1])
    ax.set_yticklabels([names[i] for i in order], fontsize=8)
    ax.set_xlabel(f"mean |SHAP value|  ({scale_label})")
    ax.set_title("Global feature importance")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{stem}_bar.{ext}", bbox_inches="tight", dpi=300)
    plt.close()

    Zd = np.asarray(Zq, dtype=np.float64).copy()
    Zd[:, list(names).index(DOC_PLAYER)] = 1.0   # doc column is a reference id, not a value
    exp = shap.Explanation(values=PHI, data=Zd, feature_names=list(names))
    plt.figure(figsize=(8, 7))
    shap.plots.beeswarm(exp, max_display=20, show=False)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{stem}_beeswarm.{ext}", bbox_inches="tight", dpi=300)
    plt.close()


def fig_interaction_heatmap(M, names, stem, title, annotate=True):
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * n, 0.9 + 0.55 * n))
    lim = np.nanmax(np.abs(M)) or 1.0
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=8)
    if annotate and n <= 14:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=6,
                        color="black" if abs(M[i, j]) < 0.6 * lim else "white")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.045)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=300)
    plt.close()


# ======================================================================
# 10.  SELF-TEST (no data, no GPU, no torch)
# ======================================================================

def run_self_test(log) -> None:
    rng = np.random.default_rng(0)
    m = 6
    a = rng.normal(size=m)
    Bm = rng.normal(size=(m, m)); Bm = np.triu(Bm, 1); Bm = Bm + Bm.T

    def f_mask(mask):
        x = np.array([(mask >> k) & 1 for k in range(m)], float)
        return a @ x + 0.5 * x @ Bm @ x

    v = np.array([f_mask(k) for k in range(1 << m)])
    phi = shapley_from_coalition_values(v, m)
    sii = sii_from_coalition_values(v, m)
    Phi = treeshap_convention(sii, phi)

    e_phi = float(np.abs(phi - (a + Bm.sum(1) / 2.0)).max())
    e_sii = float(np.abs(sii - Bm).max())
    e_eff = float(abs(phi.sum() - (v[-1] - v[0])))
    e_row = float(np.abs(Phi.sum(1) - phi).max())
    log.info("sii_math: phi err=%.2e  SII err=%.2e  efficiency err=%.2e  rowsum err=%.2e",
             e_phi, e_sii, e_eff, e_row)
    assert max(e_phi, e_sii, e_eff, e_row) < 1e-9, "interaction math self-test FAILED"

    # MC estimator against exact on a game with genuine third-order structure
    w3 = rng.normal(size=(m, m, m))

    def f3(mask):
        x = np.array([(mask >> k) & 1 for k in range(m)], float)
        return float(np.einsum("ijk,i,j,k->", w3, x, x, x)) + x.sum() ** 2

    v3 = np.array([f3(k) for k in range(1 << m)])
    exact3 = sii_from_coalition_values(v3, m)
    r = np.random.default_rng(7)
    errs = []
    for n in (500, 5000):
        est = np.zeros((m, m))
        for i in range(m):
            for j in range(i + 1, m):
                others = [k for k in range(m) if k not in (i, j)]
                acc = 0.0
                for _ in range(n):
                    s = int(r.integers(0, m - 1))
                    S = r.choice(others, size=s, replace=False) if s else []
                    base = 0
                    for k in S:
                        base |= 1 << int(k)
                    acc += (f3(base | (1 << i) | (1 << j)) - f3(base | (1 << i))
                            - f3(base | (1 << j)) + f3(base))
                est[i, j] = est[j, i] = acc / n
        errs.append(float(np.abs(est - exact3).max()))
    log.info("sii_math: MC max-abs error  n=500 -> %.4f,  n=5000 -> %.4f", *errs)
    assert errs[1] < errs[0], "MC estimator did not converge"
    log.info("SELF-TEST PASSED.")


# ======================================================================
# 11.  MAIN
# ======================================================================

def setup_logging(logdir: str) -> logging.Logger:
    os.makedirs(logdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logger = logging.getLogger("dotnet.explain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(os.path.join(logdir, f"explain_{stamp}.log")); fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


def _partial_path(pdir: str, tag: str, row: int) -> str:
    return os.path.join(pdir, f"{tag}_row{row:06d}.npz")


def _settings_fingerprint(xcfg: "ExplainConfig", cfg) -> str:
    """Hash of every setting that changes the VALUE of phi.

    Resuming a run with different settings would silently mix, say, nsamples=512
    and nsamples=2048 patients into one pooled table — an error that no output
    would reveal. Cosmetic settings (batch size, figures, CAM) are excluded.
    """
    import hashlib
    keys = dict(model=xcfg.model, horizon=xcfg.horizon, cohort=xcfg.cohort,
                output_scale=xcfg.output_scale, logit_clip=xcfg.logit_clip,
                n_background=xcfg.n_background, stage1_method=xcfg.stage1_method,
                nsamples=xcfg.nsamples, stage1_replicates=xcfg.stage1_replicates,
                seed=cfg.seed, n_splits=cfg.n_splits,
                date_min=str(cfg.internal_date_min))
    blob = json.dumps(keys, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def _save_partial(path: str, **arrays) -> None:
    """Atomic write: a killed process can never leave a half-written .npz behind.

    np.savez straight to `path` leaves a truncated file if the process dies
    mid-write; the resume check would then skip it and the later gather step
    would fail on the whole fold. Writing to a temp name and renaming makes the
    file appear complete or not at all (os.replace is atomic within a filesystem).
    """
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_partial(path: str, fingerprint: str, log) -> Optional[dict]:
    """Return the cached patient result, or None if it is missing, unreadable, or
    was produced under different settings. Unreadable files are deleted so the
    patient is simply recomputed."""
    if not os.path.exists(path):
        return None
    try:
        d = dict(np.load(path, allow_pickle=False))
    except Exception as e:
        log.warning("partial file unreadable (%s: %s) — recomputing.",
                    type(e).__name__, os.path.basename(path))
        try:
            os.remove(path)
        except OSError:
            pass
        return None
    if {"phi", "base", "phi_sd", "z", "fx", "row"} - set(d):
        log.warning("partial file incomplete (%s) — recomputing.", os.path.basename(path))
        os.remove(path)
        return None
    got = str(d.get("fingerprint", np.array("none")).item()
              if hasattr(d.get("fingerprint", None), "item") else d.get("fingerprint"))
    if got != fingerprint:
        return {"__stale__": True, "fingerprint": got}
    return d


def run_one_fold(ev, cfg, xcfg, fold: int, outdir: str, log) -> dict:
    """Explain every selected patient of one fold's query set. Returns a summary dict.

    Called once per fold; with --folds 0 1 2 3 4 and --global-n 0 every patient in
    the internal cohort is explained exactly once, by the fold model that did not
    train on them. That is the explanation analogue of the pooled out-of-fold
    estimand used for the discrimination results, and it is the only way to explain
    the whole cohort without a patient being scored by a model that saw them.
    """
    label = ev.HORIZON_TO_LABEL[xcfg.horizon]
    spec = cfg.model_registry[xcfg.model]
    tag = f"{xcfg.model}_{xcfg.horizon}_fold{fold}_{xcfg.cohort}"
    selfcheck: List[dict] = []

    # ---------- cohort + split, exactly as in the evaluation script ----------
    internal_df = pd.read_csv(cfg.internal_csv)
    apply_date = not (xcfg.model == "tabular" and cfg.tabular_ignores_date_filter)
    int_cohort = ev.build_cohort(internal_df, label, cfg, apply_date_filter=apply_date)
    splits = ev.make_splits(int_cohort, label, cfg)
    train_idx, val_idx = splits[fold]
    train_df = int_cohort.iloc[train_idx].reset_index(drop=True)
    val_df = int_cohort.iloc[val_idx].reset_index(drop=True)
    log.info("cohort n=%d  fold %d: train=%d val=%d  prevalence(train)=%.3f",
             len(int_cohort), fold, len(train_df), len(val_df),
             float(np.mean(train_df[label].values)))

    if xcfg.cohort == "external":
        ext_df = pd.read_csv(cfg.external_csv)
        query_df = ev.build_cohort(ext_df, label, cfg, apply_date_filter=False)
        supp_df = (int_cohort.reset_index(drop=True)
                   if (xcfg.model == "mm_icl" and cfg.icl_external_support == "full_internal")
                   else train_df)
    else:
        query_df = val_df
        supp_df = train_df

    # ---------- which patients ----------
    if xcfg.patient_index is not None:
        rows = [int(xcfg.patient_index)]
    elif xcfg.global_n <= 0:
        rows = list(range(len(query_df)))                 # EVERY patient
    else:
        rng = np.random.default_rng(cfg.seed)
        n = min(xcfg.global_n, len(query_df))
        rows = sorted(rng.choice(len(query_df), size=n, replace=False).tolist())

    if xcfg.n_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % xcfg.n_shards == xcfg.shard]
        log.info("shard %d/%d -> %d patients", xcfg.shard, xcfg.n_shards, len(rows))

    n_inter = len(rows) if xcfg.interaction_n <= 0 else min(xcfg.interaction_n, len(rows))
    B_eff = len(train_df) if xcfg.n_background == 0 else min(xcfg.n_background, len(train_df))
    budget = budget_report(xcfg, len(rows), n_inter if xcfg.interaction_mode != "none" else 0,
                           B_eff, 1, log)
    if xcfg.dry_run:
        # Deliberately before any torch import: sizing a job must not need a GPU node.
        return dict(fold=fold, dry_run=True, **budget)

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    # ---------- background, embedder, documents, model ----------
    bg_df, _ = medoid_background(ev, train_df, xcfg.n_background, cfg.seed, log)
    tab_embedder = TabEmbedder(ev, cfg, supp_df[ev.FEATURE_COLS].values,
                               supp_df[label].values, device, xcfg.embed_chunk, log)
    bg_docs = ev._load_docs(bg_df)
    query_docs = ev._load_docs(query_df)
    docs = DocBank(query_docs, bg_docs, device)

    predict_rows, model, reference_forward = build_predict_fn(
        ev, cfg, xcfg, xcfg.model, spec, supp_df, label, fold,
        tab_embedder, docs, device, log)

    bg_z = np.column_stack([np.asarray(bg_df[ev.FEATURE_COLS].values, dtype=np.float64),
                            np.arange(len(bg_df), dtype=np.float64)])
    Xq = np.asarray(query_df[ev.FEATURE_COLS].values, dtype=np.float64)
    tab_embedder.pin(bg_z[:, :-1])       # background rows are reused by every patient

    # ---------- self-check 1: parity with the cached manuscript predictions ----------
    if xcfg.verify_against_cache:
        cached = ev.load_prediction(cfg, xcfg.model, xcfg.horizon, xcfg.cohort, fold)
        if cached is None:
            log.warning("cache_parity: no cached predictions found — skipping.")
        else:
            docs.active_query = None
            with docs.as_bank(query_docs):
                probs_here = predict_rows(Xq, np.arange(len(Xq)))
            dp = float(np.max(np.abs(probs_here - cached["y_prob"])))
            from sklearn.metrics import roc_auc_score
            try:
                dauc = float(roc_auc_score(cached["y_true"], probs_here)
                             - roc_auc_score(cached["y_true"], cached["y_prob"]))
            except Exception:
                dauc = float("nan")
            log.info("cache_parity: max|dp|=%.3e  dAUROC=%+.5f", dp, dauc)
            selfcheck.append(dict(fold=fold, check="cache_parity", max_abs_dprob=dp,
                                  d_auroc=dauc, passed=bool(dp < 1e-4)))
            if dp >= 1e-4:
                log.error("cache_parity FAILED — the explainer is not reproducing the cached "
                          "predictions. Do not report these explanations until this is resolved.")

    # ---------- self-check 2: ICL fast path ----------
    if reference_forward is not None:
        ids = np.arange(min(8, len(Xq), docs.bg.shape[0]))
        p_fast = predict_rows(Xq[:len(ids)], ids)
        p_ref = reference_forward(Xq[:len(ids)], ids)
        d = float(np.max(np.abs(p_fast - p_ref)))
        log.info("icl_fastpath: max|dp|=%.3e", d)
        selfcheck.append(dict(fold=fold, check="icl_fastpath", max_abs_dprob=d,
                              passed=bool(d < 1e-5)))
        assert d < 1e-4, "cached-support ICL path diverges from model.forward()"

    # Auto ceiling: 4x the largest planned per-patient cost. Generous enough that
    # correct settings never trip it, tight enough to catch a genuine runaway.
    if xcfg.max_evals < 0:
        planned = max(budget["stage1_evals_per_patient"],
                      budget["interaction_evals_per_patient"])
        auto = int(4 * max(planned, 1000))
        log.info("per-patient eval guard: %s (auto = 4x planned %s/patient)",
                 f"{auto:,}", f"{planned:,}")
    else:
        auto = xcfg.max_evals
        if auto > 0 and auto < 2 * max(budget["stage1_evals_per_patient"], 1):
            log.warning("--max-evals %s is below 2x the planned per-patient cost %s. "
                        "It will trip on correct settings; consider --max-evals -1 (auto).",
                        f"{auto:,}", f"{budget['stage1_evals_per_patient']:,}")
    game = CoalitionGame(predict_rows, list(ev.FEATURE_COLS), bg_z,
                         xcfg.output_scale, xcfg.logit_clip, log, auto)
    game.cache_max = xcfg.cache_max
    names = game.feature_names
    scale_label = "log-odds" if xcfg.output_scale == "logit" else "probability"

    # ---------- STAGE 1, one patient at a time, checkpointed ----------
    pdir = os.path.join(outdir, "partial")
    os.makedirs(pdir, exist_ok=True)
    log.info("Explaining %d patient(s) from the %s query set (n=%d), fold %d.",
             len(rows), xcfg.cohort, len(query_df), fold)

    fp = _settings_fingerprint(xcfg, cfg)
    log.info("settings fingerprint: %s (partial/ files from any other settings are "
             "not reused)", fp)

    # A stale fingerprint means the directory holds results computed under different
    # settings. Silently mixing them would corrupt the pooled table, so stop.
    stale = []
    for r in rows:
        chk_ = _load_partial(_partial_path(pdir, tag, r), fp, log)
        if chk_ is not None and chk_.get("__stale__"):
            stale.append((r, chk_["fingerprint"]))
    if stale and xcfg.resume:
        raise SystemExit(
            f"{len(stale)} partial file(s) in {pdir} were computed with different "
            f"settings (e.g. row {stale[0][0]}: fingerprint {stale[0][1]} != {fp}).\n"
            "Resuming would mix estimates from different nsamples/background/scale "
            "settings into one pooled table. Either restore the original settings, "
            "or use a fresh --outdir, or pass --no-resume to recompute.")

    t0 = time.time()
    done = 0
    for c, r in enumerate(rows):
        ppath = _partial_path(pdir, tag, r)
        if xcfg.resume and _load_partial(ppath, fp, log) is not None:
            continue
        game.new_patient()
        tab_embedder.new_patient(xcfg.cache_max)
        docs.active_query = query_docs[r].to(device)
        qz = np.append(Xq[r], -1.0)
        fx = float(game(qz.reshape(1, -1))[0])
        phi, base, phi_sd = stage1_shap_replicated(game, qz, xcfg, log,
                                                   seed0=cfg.seed + 1000 * fold + r)
        _save_partial(ppath, phi=phi, base=base, phi_sd=phi_sd, z=qz, fx=fx,
                      row=r, fold=fold, fingerprint=np.array(fp))
        done += 1
        if done % 10 == 0 or done == 1:
            el = time.time() - t0
            rate = el / max(done, 1)
            left = rate * (len(rows) - c - 1)
            log.info("  stage1 %d/%d  (%.1f s/patient, ~%.1f min left, evals=%s)",
                     c + 1, len(rows), rate, left / 60.0, f"{game.n_evals:,}")

    # ---------- a shard stops here ----------
    # Every worker sees only its 1/N slice, so writing fold-level aggregates now
    # would race N ways and leave an importance table built from a fraction of the
    # cohort — plausible-looking and wrong. Aggregation is the job of the single
    # unsharded pass that runs afterwards and resumes all partial/ files.
    if xcfg.n_shards > 1:
        n_done = sum(1 for r in rows
                     if _load_partial(_partial_path(pdir, tag, r),
                                      _settings_fingerprint(xcfg, cfg), log) is not None)
        log.info("shard %d/%d finished fold %d: %d/%d patients written to partial/. "
                 "No aggregates written — run the same command WITHOUT --shard/--n-shards "
                 "once all shards are done to pool and produce figures.",
                 xcfg.shard, xcfg.n_shards, fold, n_done, len(rows))
        return dict(fold=fold, n=0, shard=xcfg.shard, n_shards=xcfg.n_shards,
                    n_done=n_done, sharded=True, n_evals=game.n_evals)

    # ---------- gather this fold ----------
    got = []
    missing = []
    for r in rows:
        d = _load_partial(_partial_path(pdir, tag, r), fp, log)
        if d is None or d.get("__stale__"):
            missing.append(r)
        else:
            got.append(d)
    if missing:
        log.warning("%d/%d patients missing from partial/ (e.g. rows %s). "
                    "Re-run the same command to finish them; the pooled tables below "
                    "cover only what is present.", len(missing), len(rows), missing[:5])
    if not got:
        log.error("fold %d produced nothing.", fold)
        return dict(fold=fold, n=0)
    rows_done = [int(g["row"]) for g in got]
    PHI = np.stack([g["phi"] for g in got])
    PHI_SD = np.stack([g["phi_sd"] for g in got])
    BASE = np.array([float(g["base"]) for g in got])
    ZQ = np.stack([g["z"] for g in got])
    FX = np.array([float(g["fx"]) for g in got])

    eff = np.abs(PHI.sum(axis=1) + BASE - FX)
    selfcheck.append(dict(fold=fold, check="efficiency", max_abs_error=float(eff.max()),
                          mean_abs_error=float(eff.mean()),
                          passed=bool(eff.max() < 5e-2 * max(1.0, float(np.abs(FX).max())))))
    if xcfg.stage1_replicates > 1:
        rel = np.nanmedian(PHI_SD / (np.abs(PHI) + 1e-12))
        log.info("stage1 convergence: median across-replicate SD / |phi| = %.3f", rel)
        selfcheck.append(dict(fold=fold, check="stage1_convergence",
                              median_rel_sd=float(rel), passed=bool(rel < 0.25)))
        if rel >= 0.25:
            log.warning("KernelSHAP has not converged at nsamples=%d (median rel SD %.2f). "
                        "Raise --nsamples or --stage1-replicates before trusting ranks.",
                        xcfg.nsamples, rel)

    np.savez(os.path.join(outdir, f"shap_{tag}.npz"),
             phi=PHI, phi_sd=PHI_SD, base=BASE, z=ZQ, fx=FX,
             rows=np.asarray(rows_done), feature_names=np.array(names, dtype=object),
             output_scale=xcfg.output_scale)

    imp = pd.DataFrame({"feature": names,
                        "mean_abs_shap": np.abs(PHI).mean(axis=0),
                        "mean_shap": PHI.mean(axis=0),
                        "mc_sd": np.nanmean(PHI_SD, axis=0)}).sort_values(
        "mean_abs_shap", ascending=False)
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp.insert(0, "cohort", xcfg.cohort)
    imp.insert(0, "fold", fold)
    imp.insert(0, "horizon", xcfg.horizon)
    imp.insert(0, "model", xcfg.model)
    imp.insert(0, "n_patients", len(rows_done))
    imp.to_csv(os.path.join(outdir, f"shap_global_importance_{tag}.csv"), index=False)
    log.info("fold %d: %s ranks %d/%d by mean|SHAP| (%.4f %s), n=%d.",
             fold, DOC_PLAYER, int(imp.loc[imp.feature == DOC_PLAYER, "rank"].iloc[0]),
             len(names), float(imp.loc[imp.feature == DOC_PLAYER, "mean_abs_shap"].iloc[0]),
             scale_label, len(rows_done))

    stem = os.path.join(outdir, f"fig_shap_{tag}")
    if len(rows_done) > 1:
        fig_global_bar_and_beeswarm(PHI, ZQ, names, stem, scale_label)
    fig_local_waterfall(PHI[0], BASE[0], ZQ[0], names, f"{stem}_waterfall",
                        f"{xcfg.model} · {xcfg.horizon} · fold {fold} · row {rows_done[0]}")

    # ---------- STAGE 1b: INTERACTIONS ----------
    inter_summary = None
    if xcfg.interaction_mode != "none":
        order = np.argsort(-np.abs(PHI).mean(axis=0))
        doc_p = names.index(DOC_PLAYER)
        sel = [int(p) for p in order if p != doc_p][:xcfg.top_k] + [doc_p]
        sel_names = [names[p] for p in sel]
        log.info("Interaction players (%s): %s", xcfg.interaction_mode, sel_names)

        inter_rows = rows_done if xcfg.interaction_n <= 0 else rows_done[:xcfg.interaction_n]
        SII_all, PHI_R_all = [], []
        mc_rng = np.random.default_rng(cfg.seed + fold)

        if xcfg.interaction_mode == "mc":
            pair_players = [int(p) for p in order[:xcfg.mc_top_k]]
            if doc_p not in pair_players:
                pair_players = pair_players[:-1] + [doc_p]
            sel, sel_names = pair_players, [names[p] for p in pair_players]

        for c, r in enumerate(inter_rows):
            game.new_patient()          # also resets the per-patient eval guard
            tab_embedder.new_patient(xcfg.cache_max)
            docs.active_query = query_docs[r].to(device)
            qz = np.append(Xq[r], -1.0)
            if xcfg.interaction_mode == "exact":
                res = exact_sii_reduced(game, qz, sel)
                SII_all.append(res["sii"]); PHI_R_all.append(res["phi"])
            else:
                sii, _se = mc_sii_full(game, qz, sel, xcfg.mc_samples, mc_rng, log)
                SII_all.append(sii)
                PHI_R_all.append(PHI[rows_done.index(r)][sel])
            if c % 5 == 0:
                log.info("  interactions %d/%d (evals=%s)", c + 1, len(inter_rows),
                         f"{game.n_evals:,}")

        SII_all = np.asarray(SII_all)
        PHI_R_all = np.asarray(PHI_R_all)
        PHI_MAT = np.stack([treeshap_convention(SII_all[i], PHI_R_all[i])
                            for i in range(len(SII_all))])

        if xcfg.interaction_mode == "exact":
            from scipy.stats import spearmanr
            full = np.stack([PHI[rows_done.index(r)][sel] for r in inter_rows])
            rho = float(spearmanr(full.ravel(), PHI_R_all.ravel()).statistic)
            log.info("reduced_vs_full: Spearman(phi_reduced, phi_kernel) = %.3f", rho)
            selfcheck.append(dict(fold=fold, check="reduced_vs_full", spearman=rho,
                                  passed=bool(rho > 0.8)))
            if rho <= 0.8:
                log.warning("The reduced game re-ranks the selected players (rho=%.2f). "
                            "Raise --top-k or use --interaction-mode mc.", rho)
        rowsum_err = float(np.max(np.abs(PHI_MAT.sum(axis=2) - PHI_R_all)))
        selfcheck.append(dict(fold=fold, check="sii_rowsum", max_abs_error=rowsum_err,
                              passed=bool(rowsum_err < 1e-8)))

        istem = os.path.join(outdir, f"interaction_{tag}_{xcfg.interaction_mode}")
        np.savez(f"{istem}.npz", sii=SII_all, Phi=PHI_MAT, phi_reduced=PHI_R_all,
                 players=np.asarray(sel), names=np.array(sel_names, dtype=object),
                 rows=np.asarray(inter_rows), output_scale=xcfg.output_scale)

        pairs = []
        for a in range(len(sel)):
            for b in range(a + 1, len(sel)):
                v = SII_all[:, a, b]
                pairs.append(dict(model=xcfg.model, horizon=xcfg.horizon, fold=fold,
                                  cohort=xcfg.cohort,
                                  feature_i=sel_names[a], feature_j=sel_names[b],
                                  mean_SII=float(v.mean()),
                                  mean_abs_SII=float(np.abs(v).mean()),
                                  sd_SII=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                                  involves_document=bool(DOC_PLAYER in (sel_names[a], sel_names[b]))))
        pdf_ = pd.DataFrame(pairs).sort_values("mean_abs_SII", ascending=False)
        pdf_.to_csv(f"{istem}_pairs.csv", index=False)

        share = float(np.mean([interaction_share(P) for P in PHI_MAT]))
        di = sel_names.index(DOC_PLAYER)
        doc_off = float(np.mean([np.abs(np.delete(P[di], di)).sum() for P in PHI_MAT]))
        doc_tot = float(np.mean([np.abs(P[di]).sum() for P in PHI_MAT]))
        inter_summary = dict(model=xcfg.model, horizon=xcfg.horizon, fold=fold,
                             cohort=xcfg.cohort, mode=xcfg.interaction_mode,
                             output_scale=xcfg.output_scale, n_players=len(sel),
                             n_patients=len(inter_rows), n_background=game.B,
                             interaction_share=share,
                             document_interaction_share=(doc_off / doc_tot) if doc_tot else np.nan,
                             top_pair=f"{pdf_.iloc[0].feature_i} x {pdf_.iloc[0].feature_j}",
                             top_pair_mean_abs_SII=float(pdf_.iloc[0].mean_abs_SII),
                             largest_main_effect=float(
                                 np.abs(np.diagonal(PHI_MAT, axis1=1, axis2=2)).mean(0).max()))
        pd.DataFrame([inter_summary]).to_csv(f"{istem}_summary.csv", index=False)
        log.info("fold %d interaction share %.3f | document share %.3f | top pair %s (%.4f)",
                 fold, share, inter_summary["document_interaction_share"],
                 inter_summary["top_pair"], inter_summary["top_pair_mean_abs_SII"])

        fig_interaction_heatmap(SII_all.mean(axis=0), sel_names, f"{istem}_heatmap_sii",
                                f"Mean Shapley interaction index ({scale_label})")
        fig_interaction_heatmap(np.abs(PHI_MAT).mean(axis=0), sel_names,
                                f"{istem}_heatmap_absPhi",
                                f"Mean |interaction value| ({scale_label}); diagonal = main effect")

    # ---------- optional tree surrogate cross-check ----------
    if xcfg.tree_proxy:
        try:
            import torch as _t
            img_spec = cfg.model_registry["image"]
            ck = os.path.join(img_spec.ckpt_dir,
                              img_spec.ckpt_template.format(label=label, fold=fold))
            mods = ev._build_torch_modules()
            imod = mods["AttentionClassifier"](embed_dim=img_spec.arch["embed_dim"],
                                               num_heads=img_spec.arch["num_heads"]).to(device)
            imod.load_state_dict(_t.load(ck, map_location=device))
            imod.eval()
            with _t.no_grad():
                dsc = [imod(query_docs[st:st + 32].to(device)).float().cpu().numpy()
                       for st in range(0, len(query_docs), 32)]
            doc_score = np.concatenate(dsc)
            with docs.as_bank(query_docs):
                p_model = predict_rows(Xq, np.arange(len(Xq)))
            pc = np.clip(p_model, 1e-6, 1 - 1e-6)
            tp = tree_proxy_interactions(ev, xcfg, query_df, doc_score,
                                         np.log(pc / (1 - pc)), log)
            np.savez(os.path.join(outdir, f"tree_proxy_{tag}.npz"),
                     interaction=tp["interaction"], names=np.array(tp["names"], dtype=object),
                     fidelity_r2=tp["fidelity_r2"], fidelity_spearman=tp["fidelity_spearman"])
            fig_interaction_heatmap(np.abs(tp["interaction"]).mean(axis=0), tp["names"],
                                    os.path.join(outdir, f"fig_tree_proxy_{tag}"),
                                    f"Tree surrogate mean |interaction| "
                                    f"(fidelity R2={tp['fidelity_r2']:.2f})", annotate=False)
            selfcheck.append(dict(fold=fold, check="tree_proxy_fidelity", r2=tp["fidelity_r2"],
                                  spearman=tp["fidelity_spearman"],
                                  passed=bool(tp["fidelity_r2"] > 0.8)))
        except Exception as e:
            log.error("tree proxy failed: %s", e)

    # ---------- STAGE 2 ----------
    if xcfg.cam:
        r = rows_done[0]
        emb_file = query_df.iloc[r]["embedding_file"]
        img = emb_file.replace(".pt", ".png").replace(xcfg.image_dir_from, xcfg.image_dir_to)
        if not os.path.exists(img):
            log.error("[cam] image not found: %s — pass --image-dir-from/--image-dir-to.", img)
        else:
            stage2_document_saliency(ev, cfg, xcfg, label, fold, query_docs[r], img,
                                     os.path.join(outdir, f"fig_cam_{tag}_row{r}"), log)

    pd.DataFrame(selfcheck).to_csv(
        os.path.join(outdir, f"explain_selfcheck_{tag}.csv"), index=False)
    log.info("fold %d done. evaluations=%s  TabPFN rows embedded=%s  cache clears=%d",
             fold, f"{game.n_evals:,}", f"{tab_embedder.n_embedded:,}", game.n_cache_clears)

    return dict(fold=fold, n=len(rows_done), tag=tag, selfcheck=selfcheck,
                importance=imp, interaction=inter_summary, n_evals=game.n_evals)


# ======================================================================
# ENTRY POINT
# ======================================================================

def run(cfg, self_test: bool = False) -> None:
    """Run the explainability stage from a loaded config object."""
    from .config import to_eval_config, to_explain_config

    xcfg = to_explain_config(cfg)
    if not (0 <= xcfg.shard < xcfg.n_shards):
        raise SystemExit(f"explain.shard must satisfy 0 <= shard < n_shards "
                         f"(got {xcfg.shard}/{xcfg.n_shards})")

    if self_test:
        log = setup_logging(os.path.join(xcfg.outdir or "results/explain", "logs"))
        run_self_test(log)
        return

    ecfg = to_eval_config(cfg)
    if xcfg.seed is not None:
        ecfg.seed = xcfg.seed
    ev.set_seed(ecfg.seed)

    outdir = xcfg.outdir or os.path.join(ecfg.outdir, "explain")
    os.makedirs(outdir, exist_ok=True)
    log = setup_logging(os.path.join(outdir, "logs"))
    log.info("Settings inherited from: %s", cfg.get("_config_path", "config.yaml"))
    log.info("EXPLAIN CONFIG: %s", json.dumps(asdict(xcfg), default=str))
    log.info("%d tabular players + 1 document player = %d",
             len(ev.FEATURE_COLS), len(ev.FEATURE_COLS) + 1)

    if xcfg.model not in ("mm_fcn", "mm_icl"):
        raise SystemExit(f"explain.model must be mm_fcn or mm_icl (got {xcfg.model!r})")
    if xcfg.horizon not in ev.HORIZON_TO_LABEL:
        raise SystemExit(f"explain.horizon must be one of {list(ev.HORIZONS)} "
                         f"(got {xcfg.horizon!r})")
    bad = [f for f in xcfg.folds if not (0 <= f < ecfg.n_splits)]
    if bad:
        raise SystemExit(f"explain.folds out of range for n_splits={ecfg.n_splits}: {bad}")

    _report(ecfg, xcfg, outdir, log)


def _report(cfg, xcfg, outdir, log) -> None:
    """Explain each requested fold, then pool, self-check and write the summaries."""
    results = []
    for fold in xcfg.folds:
        log.info("================ FOLD %d ================", fold)
        try:
            results.append(run_one_fold(ev, cfg, xcfg, fold, outdir, log))
        except Exception as e:
            log.exception("fold %d failed: %s", fold, e)

    if xcfg.dry_run:
        tot = sum(r.get("total_evals", 0) for r in results)
        log.info("DRY RUN: %s model evaluations across %d fold(s). Nothing was computed.",
                 f"{tot:,}", len(results))
        return

    if any(r.get("sharded") for r in results):
        tot = sum(r.get("n_done", 0) for r in results)
        log.info("SHARD %d/%d COMPLETE: %d patient-results in partial/ across %d fold(s).",
                 xcfg.shard, xcfg.n_shards, tot, len(results))
        log.info("When every shard has finished, rerun with shard=0 and n_shards=1 to "
                 "pool the results, add interactions and draw the figures.")
        return

    good = [r for r in results if r.get("n")]

    # ---------- pooled out-of-fold view ----------
    if len(good) > 1 and xcfg.cohort == "internal":
        imp = pd.concat([r["importance"] for r in good], ignore_index=True)
        # Vectorised patient-weighted aggregation. groupby.apply's handling of the
        # group key changed across pandas versions; .agg on precomputed products is
        # stable and keeps integer columns integral.
        imp = imp.assign(_wa=imp.mean_abs_shap * imp.n_patients,
                         _ws=imp.mean_shap * imp.n_patients)
        pooled = imp.groupby("feature", as_index=False).agg(
            _wa=("_wa", "sum"), _ws=("_ws", "sum"), _w=("n_patients", "sum"),
            sd_across_folds=("mean_abs_shap", lambda v: v.std(ddof=1)),
            worst_fold_rank=("rank", "max"), best_fold_rank=("rank", "min"))
        pooled["mean_abs_shap"] = pooled._wa / pooled._w
        pooled["mean_shap"] = pooled._ws / pooled._w
        pooled["n_patients"] = pooled._w.astype(int)
        pooled["worst_fold_rank"] = pooled.worst_fold_rank.astype(int)
        pooled["best_fold_rank"] = pooled.best_fold_rank.astype(int)
        pooled = (pooled.drop(columns=["_wa", "_ws", "_w"])
                        .sort_values("mean_abs_shap", ascending=False)
                        .reset_index(drop=True))
        pooled = pooled[["feature", "mean_abs_shap", "mean_shap", "sd_across_folds",
                         "n_patients", "best_fold_rank", "worst_fold_rank"]]
        pooled["rank"] = np.arange(1, len(pooled) + 1)
        pooled.insert(0, "n_folds", len(good))
        pooled.insert(0, "cohort", xcfg.cohort)
        pooled.insert(0, "horizon", xcfg.horizon)
        pooled.insert(0, "model", xcfg.model)
        oof = os.path.join(outdir,
                           f"shap_pooled_oof_{xcfg.model}_{xcfg.horizon}_{xcfg.cohort}.csv")
        pooled.to_csv(oof, index=False)
        d = pooled[pooled.feature == DOC_PLAYER].iloc[0]
        log.info("POOLED OOF over %d folds, n=%d patients: %s ranks %d/%d "
                 "(fold-to-fold rank range %d-%d).",
                 len(good), int(pooled.n_patients.max()), DOC_PLAYER,
                 int(d["rank"]), len(pooled), int(d.best_fold_rank), int(d.worst_fold_rank))
        log.info("Wrote %s", oof)

    chk = [c for r in good for c in r["selfcheck"]]
    if chk:
        pd.DataFrame(chk).to_csv(
            os.path.join(outdir,
                         f"explain_selfcheck_{xcfg.model}_{xcfg.horizon}_{xcfg.cohort}_allfolds.csv"),
            index=False)
        failed = [c for c in chk if c.get("passed") is False]
        if failed:
            log.error("SELF-CHECKS FAILED: %s",
                      sorted({f"fold{c['fold']}:{c['check']}" for c in failed}))
        else:
            log.info("All %d self-checks passed across %d fold(s).", len(chk), len(good))

    inter = [r["interaction"] for r in good if r.get("interaction")]
    if inter:
        pd.DataFrame(inter).to_csv(
            os.path.join(outdir,
                         f"interaction_summary_{xcfg.model}_{xcfg.horizon}_{xcfg.cohort}_allfolds.csv"),
            index=False)

    log.info("Total evaluations across folds: %s",
             f"{sum(r.get('n_evals', 0) for r in good):,}")
    log.info("Outputs in %s", outdir)
