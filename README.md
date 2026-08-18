# DoTNet

Document-and-Tabular Network for predicting long-term PAP (positive airway
pressure) persistence from polysomnography reports.

A patient's PSG report contains more than the numbers a technician transcribes
into a structured field. DoTNet feeds the **report page image** through a
document-vision encoder alongside the **26 structured PSG variables**, fuses the
two with a learned per-instance gate, and predicts adherence at 1–5 years.

```
PSG report ──┬─→ page image ──→ ColQwen2 tokens ──→ cross-attention pooler ─┐
             │                                                     learned gate ──→ adherence
             └─→ regex parse ──→ 26 variables ──→ TabPFN embedding ─────────┘
```

Four models are evaluated head to head:

| model | inputs | notes |
|---|---|---|
| `tabular` | 26 PSG variables | TabPFN, refit per fold — no saved weights |
| `image` | report page image | cross-attention pooler + FFN head |
| `mm_fcn` | both | gated fusion, parametric FCN head |
| `mm_icl` | both | gated fusion + distance gate + in-context decoder |

---

## Install

```bash
git clone <this repo> && cd DoTNet
pip install -r requirements.txt
```

`extract` additionally needs LibreOffice on `PATH` (only if you start from
`.docx`), and a CUDA GPU is strongly recommended for `train` / `infer` /
`explain`.

Verify the install without any data, checkpoints or GPU:

```bash
python test_smoke.py                 # config, model shapes, checkpoint loading
python -m dotnet infer   --self-test # metrics, statistics, tables, figures
python -m dotnet explain --self-test # Shapley + interaction estimators
```

---

## The four commands

Every stage reads `config.yaml`. Nothing else holds a path or a hyperparameter.

```bash
python -m dotnet extract    # PSG reports  -> page images, parsed CSV, ColQwen2 embeddings
python -m dotnet train      # image-only pooler, then the mm_fcn multimodal model
python -m dotnet infer      # predictions -> metrics, statistics, tables, figures
python -m dotnet explain    # Shapley values, interaction indices, document saliency
```

Override any config leaf without editing the file (value is parsed as YAML,
repeatable):

```bash
python -m dotnet infer --set eval.horizons='["5yr"]' --set eval.n_bootstrap=200
python -m dotnet explain --set explain.model=mm_icl --set explain.folds='[0,1,2,3,4]'
python -m dotnet train -c experiments/tuned.yaml
```

Useful flags:

```bash
python -m dotnet infer --from-cache results/predictions   # rebuild the whole report, no model loading
python -m dotnet explain --dry-run                        # print the evaluation budget and stop
```

---

## Data contract

`extract` produces the raw material; you supply the join to your outcome table.
Both `paths.internal_csv` and `paths.external_csv` must be a CSV with one row per
PSG study and these columns:

| column | meaning |
|---|---|
| `ID` | patient identifier — **groups the CV split**, so a patient never straddles folds |
| `Date` | study date; the cohort filter is `Date >= cohort.date_min` |
| the 26 names in `feature_cols` | structured PSG variables, in that order |
| `embedding_file` | absolute path to that study's `.pt` ColQwen2 embedding |
| `adherence_1yr` … `adherence_5yr` | binary outcomes; `NaN` means "not yet observed" |

`extract` writes `embedding_index.csv` (`image_name`, `image_path`,
`embedding_file`) to make that join straightforward.

An unmatched variable is written as **`-1`, not `NaN`** — the study treats it as
"not reported by this vendor's report template", which is informative rather than
missing at random. `dropna` on a label therefore drops unobserved *outcomes*, not
unparsed *inputs*.

---

## Stage by stage

### 1. `extract`

```
.docx --LibreOffice--> .pdf --PyMuPDF--> page .png --ColQwen2--> .pt
                         └---pdfplumber + regex--> parsed_psg.csv
```

Set `extract.input_docx: null` to skip the LibreOffice step and use PDFs you
already have.

The page chosen is the last one containing `extract.page_marker` (default
`hypnogram`), falling back to the final page. **The bottom 10% of every page is
painted white** before rendering (`extract.redact_bottom_fraction`) because it
carries the interpreting physician's name and signature — identifiers that must
not reach the vision encoder. Verify this on your own report layout before
trusting it; a different template may put identifiers elsewhere.

Each `.pt` holds the full `[num_patches, 128]` token sequence, not a pooled
vector: the pooler is trained downstream, and Grad-CAM needs per-patch tokens to
map attributions back onto pixels.

The console prints which variables failed to match most often — check it. A
regex that silently returns `-1` for 40% of reports is the most likely thing to
be wrong when you point this at a new site's templates.

### 2. `train`

Trains `image` first, then `mm_fcn` starting from it:

- **`image`** — `AttentionClassifier` over document tokens alone. Its CAP pooler
  is the pretrained document encoder for `mm_fcn`, and the same checkpoint is
  what Grad-CAM attributions are taken through.
- **`mm_fcn`** — transplants `pooler.*` → `doc_pooler.*` from the image
  checkpoint and keeps a **frozen copy** as a reference. The pooler stays
  trainable, but an attention-drift MSE against the frozen twin (weighted by
  `train.hparams.lambda_reg`) keeps it near its pretrained behaviour, so the
  document branch adapts instead of collapsing onto the tabular one.

`tabular` needs no training (TabPFN is refit per fold at inference) and `mm_icl`
checkpoints come from the separate episodic-training experiment — putting either
in `train.targets` is a hard error rather than a silent no-op.

Hyperparameter search is off by default. `train.tune.enabled: true` runs Optuna
over `train.tune.search_space`, scored on mean CV AUROC, then retrains the
winner. No checkpoints are written during the search, so tuning can never leave
half-tuned weights on disk.

Checkpoints land in `train.save_dir/{image_only,mm_fcn}/` with the names
`models.<name>.ckpt_template` expects — `train` and `infer` cannot disagree about
where a checkpoint lives.

### 3. `infer`

Predictions are **written to disk before anything is computed from them**. Every
metric, test, table and figure is then rebuilt from those `.npz` files, so
`--from-cache` reproduces the entire report with no GPU, no checkpoints and no
torch import.

What it produces:

```
results/
  predictions/   {model}_{horizon}_{cohort}_fold{k}.npz   <- y_true, y_prob
  tables/        metrics_*.csv, calibration.csv, thresholds.csv,
                 paired_ttest_internal.csv, delong_external.csv, sign_tests.csv,
                 regression_check.csv, prevalence_report.csv, *.tex
  figures/       fig1_roc_by_model, fig2_roc_by_horizon, fig3_calibration,
                 fig4_threshold_diagnostics, fig5_delta_auroc  (.png + .pdf)
  logs/          the full run log
  README.md      run report (this stage writes it; not this file)
```

Statistics: bootstrap CIs; the **corrected resampled paired k-fold t-test**
(Nadeau & Bengio) for internal CV, because naive paired t-tests over overlapping
CV folds are anticonservative; **DeLong's paired test** for the external
held-out set; Benjamini–Hochberg across the comparison family.

`regression_check.csv` compares each internal AUROC against the manuscript
reference values baked into `inference.py`. Treat a FAIL as "something changed",
not necessarily "something broke" — but find out which.

### 4. `explain`

The cooperative game has the 26 tabular variables **plus one extra player**,
`PSG_report`, standing for the whole document modality. Dropping that player
swaps the patient's document embedding for a background patient's, so its
Shapley value answers the question the manuscript actually asks: *how much did
the report itself contribute to this prediction?*

- **Stage 1** — KernelSHAP (or permutation) Shapley values over an
  interventional background of `n_background` medoids drawn from the fold's
  **training** split.
- **Stage 1b** — pairwise Shapley interaction indices computed directly on the
  model through the same coalition value function: exactly on a reduced game of
  the top-`top_k` players, or by Monte Carlo over the full set. A tree surrogate
  is available as an optional cross-check and always reports its fidelity.
- **Stage 2** (`explain.cam: true`) — Grad-CAM and native pooler attention over
  the report image, taken through the image-only proxy so the map is identical
  for both decoders. (This replaces the old standalone `plot_saliency.py`.)

Six self-checks run by default and land in `explain_selfcheck_*.csv`. The one to
read first is **`cache_parity`**: it recomputes probabilities here and compares
them to the cached predictions from `infer`. If it passes, the explanation
describes the same model that produced the manuscript's numbers.

Cost scales as `patients × nsamples × n_background`, and the exact interaction
game adds `2^top_k` per patient. **Always `--dry-run` first.** Long runs are
resumable (`explain.resume`) and shardable across GPUs (`explain.shard` /
`explain.n_shards`): each shard writes to `partial/`, then one final run with
`shard: 0, n_shards: 1` pools them, adds interactions and draws the figures.

---

## Methodological commitments

These are the decisions that make the numbers defensible; they are enforced in
code, not left to the operator.

**One split, defined once.** Every internal fold — and every reconstruction of a
fold's training support for external inference — is
`StratifiedGroupKFold(n_splits=5).split(df, df[label], groups=df["ID"])`. It
doesn't shuffle, so it is deterministic without a `random_state`. `train.py`
imports `build_cohort` and `make_splits` *from* `inference.py`, so the folds a
model trains on are the same objects it is scored on. There is no second
implementation that can drift.

**One cohort.** `dropna(label) → label ∈ {0,1} → Date ≥ cohort.date_min`, applied
identically to all four models so the comparison is like-for-like. Set
`cohort.tabular_ignores_date_filter: true` to exempt the tabular baseline and
reproduce the original `tab_only.py` cohort.

**The operating point is never chosen on the data it is scored on.** Youden's J
is selected on the fold *training* split, then applied to held-out data. The
external-optimal threshold is also reported, clearly labelled as the optimistic
bound it is (`eval.report_external_optimal`).

**The mm_icl support set is explicit.** Internally, support is that fold's
training split. Externally it is the entire internal cohort
(`eval.icl_external_support: full_internal`); `fold_train` reproduces the older
per-fold behaviour. Whichever you pick is recorded in `support_manifest.csv`.

**Predictions are saved first.** Nothing downstream can quietly change a number
without leaving the raw `.npz` behind to contradict it.

---

## Gotchas

**`num_heads` is not inferable from a checkpoint.** `d_model` is auto-detected at
load time (a wrong value raises, since `strict=False` tolerates missing keys but
not shape mismatches). Head count changes computation, not parameter sizes — so a
wrong `models.<name>.arch.num_heads` in `config.yaml` **loads silently and
computes different attention**. Get it right.

**Legacy checkpoints load.** Older weights stored the fusion gate as a bare
`gate_linear`; the current layout is `gate.0.*`. `models.STATE_KEY_ALIASES`
renames them on load. Add future renames there, not in a stage.

**`tabpfn_ckpt` is deliberately not path-resolved.** A relative path *containing a
separator* is resolved against `config.yaml`'s directory; a bare filename is left
alone so the `tabpfn` package resolves it from its own model directory.

**`cam_prefix_tokens: 4` is layout-specific.** It is the number of ColQwen2 prompt
tokens (`<|im_start|>user\n<|vision_start|>`) preceding the image grid. If you
change the encoder or its prompt template, the Grad-CAM overlay will be shifted
relative to the page. The log line prints the token/grid arithmetic each run —
check it against a report you can eyeball.

**Regex parsing is site-specific.** `extract.REGEX_PATTERNS` was written against a
particular set of vendor report templates. New site, new templates, new patterns.

---

## Layout

```
config.yaml          the single source of truth
requirements.txt
test_smoke.py        runs with no data, checkpoints or GPU
dotnet/
  __main__.py        the four subcommands
  config.py          YAML -> the stage dataclasses, with --set overrides
  models.py          every architecture, defined exactly once
  extract.py         stage 1
  train.py           stage 2
  inference.py       stage 3 (also the settings source for stage 4)
  explain.py         stage 4
```

`explain.py` imports `inference.py` directly rather than restating a single
cohort rule, feature name or checkpoint path — the two cannot describe different
models.
