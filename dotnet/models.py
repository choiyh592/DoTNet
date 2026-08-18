"""Single source of truth for every DoTNet architecture.

The four training / inference / explainability scripts each carried their own copy
of these modules; small drifts between the copies (``gate`` vs ``gate_linear``,
``num_heads=4`` vs ``8``) were a live source of silent checkpoint-loading bugs.
They now live here once, and every stage imports from this file.

Checkpoint key layouts (do not rename attributes without adding an alias to
``STATE_KEY_ALIASES``):

  image   -> pooler.{queries,proj,mha.*} / proxy_head.{fc1,fc2} / classifier
  mm_fcn  -> tab_proj.* / doc_pooler.* / doc_proj.* / gate.0.* / post_fusion_norm.0.* / classifier.*
  mm_icl  -> as mm_fcn, plus dist_temp and decoder.*
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = [
    "CrossAttentionWithLearnedQueries", "MLP", "AttentionClassifier",
    "DoTPFN_Parametric", "TabPFNInContextDecoder", "DoTPFN",
    "build_modules", "STATE_KEY_ALIASES", "remap_state_keys", "load_strict_or_warn",
]


class CrossAttentionWithLearnedQueries(nn.Module):
    """Cross-Attention Pooler (CAP) from the MultiModalPFN paper.

    Compresses a variable-length document/image token sequence into a fixed-size
    vector using ``num_queries`` learned query tokens.
    """

    def __init__(self, input_dim=128, embed_dim=128, num_heads=4, num_queries=1):
        super().__init__()
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.queries = nn.Parameter(torch.randn(1, num_queries, embed_dim))
        self.proj = nn.Linear(input_dim, embed_dim) if input_dim != embed_dim else nn.Identity()
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x, return_attn=False):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x_proj = self.proj(x)
        bsz = x_proj.size(0)
        q = self.queries.expand(bsz, -1, -1)
        attn_out, attn_w = self.mha(query=q, key=x_proj, value=x_proj)
        out = attn_out.reshape(bsz, -1)
        return (out, attn_w) if return_attn else out


class MLP(nn.Module):
    """Native re-implementation of timm's Mlp (image-only FFN proxy head).

    Kept native so the package has no timm dependency; the parameter names
    (fc1/fc2) match the saved image-only checkpoints.
    """

    def __init__(self, in_features, hidden_features, out_features, drop=0.15):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class AttentionClassifier(nn.Module):
    """Image-only model: CAP pooler + FFN proxy head + linear classifier.

    The pooler is the reusable feature extractor whose weights are transplanted
    into the multimodal models (``pooler.*`` -> ``doc_pooler.*``); ``proxy_head``
    exists only for the image-only classification proxy task.
    """

    def __init__(self, embed_dim=128, num_heads=8, num_queries=1, drop=0.15):
        super().__init__()
        self.pooler = CrossAttentionWithLearnedQueries(
            input_dim=embed_dim, embed_dim=embed_dim, num_heads=num_heads, num_queries=num_queries)
        pooled_dim = embed_dim * num_queries
        self.proxy_head = MLP(pooled_dim, pooled_dim * 4, pooled_dim, drop=drop)
        self.classifier = nn.Linear(pooled_dim, 1)

    def forward(self, x):
        return self.classifier(self.proxy_head(self.pooler(x))).squeeze(-1)


class DoTPFN_Parametric(nn.Module):
    """mm_fcn: gated fusion of TabPFN embeddings and pooled document tokens, FCN head.

    ``frozen_doc_pooler`` is set during fine-tuning only: it holds a frozen copy of
    the pretrained pooler, and ``forward_features`` then returns an attention-drift
    MSE that the training loop adds to the loss (weighted by ``lambda_reg``).
    At inference it stays ``None`` and the returned ``reg_loss`` is a constant zero.
    """

    def __init__(self, tab_embed_dim, doc_input_dim=128, doc_embed_dim=128,
                 doc_num_heads=8, d_model=256, dropout=0.0):
        super().__init__()
        self.tab_proj = nn.Sequential(nn.Linear(tab_embed_dim, d_model), nn.LayerNorm(d_model))
        self.doc_pooler = CrossAttentionWithLearnedQueries(
            input_dim=doc_input_dim, embed_dim=doc_embed_dim, num_heads=doc_num_heads, num_queries=1)
        self.frozen_doc_pooler = None
        self.doc_proj = nn.Sequential(nn.Linear(doc_embed_dim, d_model), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.post_fusion_norm = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1))

    def forward_features(self, tab_emb, doc_emb):
        tab_proj = self.tab_proj(tab_emb)
        if self.frozen_doc_pooler is not None:
            doc_pooled, attn_after = self.doc_pooler(doc_emb, return_attn=True)
            with torch.no_grad():
                _, attn_before = self.frozen_doc_pooler(doc_emb, return_attn=True)
            reg_loss = nn.functional.mse_loss(attn_after, attn_before)
        else:
            doc_pooled = self.doc_pooler(doc_emb)
            reg_loss = torch.zeros((), device=tab_emb.device)
        doc_proj = self.doc_proj(doc_pooled)
        z = self.gate(torch.cat([tab_proj, doc_proj], dim=-1))
        joint = z * tab_proj + (1 - z) * doc_proj
        return self.post_fusion_norm(joint), reg_loss

    def forward(self, tab_emb, doc_emb):
        joint, reg_loss = self.forward_features(tab_emb, doc_emb)
        return self.classifier(joint).squeeze(-1), reg_loss


class TabPFNInContextDecoder(nn.Module):
    """Transformer decoder that attends over a labelled support set (mm_icl)."""

    def __init__(self, embed_dim, num_heads=4, num_layers=2, dropout=0.0):
        super().__init__()
        self.label_embedding = nn.Embedding(2, embed_dim)
        enc = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                         dim_feedforward=embed_dim * 2,
                                         dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.classifier = nn.Linear(embed_dim, 1)

    def forward(self, support_x, support_y, query_x):
        support_features = support_x + self.label_embedding(support_y.long())
        combined = torch.cat([support_features, query_x], dim=1)
        n_supp, n_query = support_x.size(1), query_x.size(1)
        n_tot = n_supp + n_query
        # Queries may not attend to one another (only to support + themselves),
        # so a query's prediction never depends on which other queries are batched.
        mask = torch.zeros(n_tot, n_tot, dtype=torch.bool, device=support_x.device)
        mask[:, n_supp:] = True
        mask.diagonal().fill_(False)
        out = self.transformer(combined, mask=mask)
        return self.classifier(out[:, n_supp:, :]).squeeze(-1)


class DoTPFN(nn.Module):
    """mm_icl: gated fusion + Mahalanobis-style distance gate + in-context decoder."""

    def __init__(self, tab_embed_dim, doc_input_dim=128, doc_embed_dim=128,
                 doc_num_heads=8, d_model=128, num_heads=4, dropout=0.0):
        super().__init__()
        self.tab_proj = nn.Linear(tab_embed_dim, d_model)
        self.doc_pooler = CrossAttentionWithLearnedQueries(
            input_dim=doc_input_dim, embed_dim=doc_embed_dim, num_heads=doc_num_heads, num_queries=1)
        self.frozen_doc_pooler = None
        self.doc_proj = nn.Sequential(nn.Linear(doc_embed_dim, d_model), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.dist_temp = nn.Parameter(torch.tensor(1.0))
        self.post_fusion_norm = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.decoder = TabPFNInContextDecoder(embed_dim=d_model, num_heads=num_heads)

    def forward_features(self, tab_emb, doc_emb, tab_dist_coeff=None):
        tab_proj = self.tab_proj(tab_emb)
        doc_pooled = self.doc_pooler(doc_emb)
        doc_proj = self.doc_proj(doc_pooled)
        z = self.gate(torch.cat([tab_proj, doc_proj], dim=-1))
        if tab_dist_coeff is not None:
            # Queries far from the support distribution lean on the document modality.
            z = z * tab_dist_coeff
        joint = z * tab_proj + (1 - z) * doc_proj
        return self.post_fusion_norm(joint), tab_proj

    def forward(self, support_tab, support_doc, support_y, query_tab, query_doc):
        support_embs, supp_tab_proj = self.forward_features(support_tab, support_doc)
        supp_mu = supp_tab_proj.mean(dim=0, keepdim=True)
        supp_var = supp_tab_proj.var(dim=0, keepdim=True) + 1e-8
        query_tab_proj = self.tab_proj(query_tab)
        sq = ((query_tab_proj - supp_mu) ** 2) / supp_var
        coeff = torch.exp(-0.5 * sq.mean(dim=-1, keepdim=True) / (self.dist_temp ** 2 + 1e-8))
        query_embs, _ = self.forward_features(query_tab, query_doc, tab_dist_coeff=coeff)
        logits = self.decoder(support_embs.unsqueeze(0), support_y.unsqueeze(0),
                              query_embs.unsqueeze(0))
        return logits.squeeze(0), torch.zeros((), device=support_tab.device)


def build_modules():
    """Registry used by inference/explain, which look modules up by string key."""
    return dict(CAP=CrossAttentionWithLearnedQueries,
                AttentionClassifier=AttentionClassifier,
                DoTPFN_Parametric=DoTPFN_Parametric,
                DoTPFN=DoTPFN)


# ----------------------------------------------------------------------
# Checkpoint loading
# ----------------------------------------------------------------------

# Older checkpoints stored the fusion gate as a bare Linear (`gate_linear`); the
# current layout is nn.Sequential(Linear, Sigmoid) -> `gate.0.*`. Same weights,
# param-free Sigmoid, so renaming is sufficient. Add future aliases here.
STATE_KEY_ALIASES = {
    "gate_linear.weight": "gate.0.weight",
    "gate_linear.bias": "gate.0.bias",
}


def remap_state_keys(state, logger=None, name=""):
    """Rename known legacy checkpoint keys to the current module layout."""
    if not any(k in state for k in STATE_KEY_ALIASES):
        return state
    new = dict(state)
    for old, new_key in STATE_KEY_ALIASES.items():
        if old in new and new_key not in new:
            new[new_key] = new.pop(old)
            if logger is not None:
                logger.info("[%s] remapped checkpoint key %s -> %s", name, old, new_key)
    return new


def load_strict_or_warn(model, state, logger, name):
    """load_state_dict(strict=False) after alias remapping, logging leftovers.

    strict=False tolerates missing/unexpected KEYS but still RAISES on shape
    mismatch -- so a wrong d_model fails loudly rather than loading garbage.
    """
    state = remap_state_keys(state, logger, name)
    incompat = model.load_state_dict(state, strict=False)
    missing = [k for k in getattr(incompat, "missing_keys", []) if "frozen_doc_pooler" not in k]
    unexpected = [k for k in getattr(incompat, "unexpected_keys", []) if "frozen_doc_pooler" not in k]
    if missing or unexpected:
        logger.warning("[%s] load_state_dict non-fatal: missing=%s unexpected=%s",
                       name, missing[:6], unexpected[:6])
