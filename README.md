# DoTNet

Document-and-Tabular Network for predicting long-term PAP (positive airway
pressure) persistence from polysomnography reports.

A patient's PSG report contains more than the numbers a technician transcribes
into a structured field. DoTNet feeds the report page image through a
document-vision encoder alongside the 26 structured PSG variables, fuses the two
with a learned per-instance gate, and predicts adherence at 1 to 5 years.

```
PSG report ──┬─→ page image ──→ ColQwen2 tokens ──→ cross-attention pooler ─┐
             │                                                     learned gate ──→ adherence
             └─→ regex parse ──→ 26 variables ──→ TabPFN embedding ─────────┘
```

Four models are evaluated head to head:

| model | inputs | notes |
|---|---|---|
| `tabular` | 26 PSG variables | TabPFN, refit per fold; no saved weights |
| `image` | report page image | cross-attention pooler + FFN head |
| `mm_fcn` | both | gated fusion, parametric FCN head |
| `mm_icl` | both | gated fusion + distance gate + in-context decoder |

---

## Install

```bash
git clone <this repo> && cd DoTNet
pip install -r requirements.txt
```

`extract` also needs LibreOffice on `PATH`, but only if you start from `.docx`.
Use a CUDA GPU for `train`, `infer` and `explain` unless you enjoy waiting.

Verify the install without any data, checkpoints or GPU:

```bash
python test_smoke.py                 # config, model shapes, checkpoint loading
python -m dotnet infer   --self-test # metrics, statistics, tables, figures
python -m dotnet explain --self-test # Shapley + interaction estimators
```

---

## The four commands

Every stage reads `config.yaml`, and paths and hyperparameters are written down
there and nowhere else.

```bash
python -m dotnet extract    # PSG reports  -> page images, parsed CSV, ColQwen2 embeddings
python -m dotnet train      # image-only pooler, then the mm_fcn multimodal model
python -m dotnet infer      # predictions -> metrics, statistics, tables, figures
python -m dotnet explain    # Shapley values, interaction indices, document saliency
```

To change one setting without editing the file, use `--set`. The value is parsed
as YAML and the flag repeats:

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
| `ID` | patient identifier; groups the CV split, so a patient never straddles folds |
| `Date` | study date; the cohort filter is `Date >= cohort.date_min` |
| the 26 names in `feature_cols` | structured PSG variables, in that order |
| `embedding_file` | absolute path to that study's `.pt` ColQwen2 embedding |
| `adherence_1yr` ... `adherence_5yr` | binary outcomes; `NaN` means "not yet observed" |

To make that join easier, `extract` writes `embedding_index.csv` with
`image_name`, `image_path` and `embedding_file`.

An unmatched variable is written as `-1`, not `NaN`. The study reads it as "this
vendor's template doesn't report this field", which is a fact about the template
rather than a value missing at random. So `dropna` on a label drops unobserved
*outcomes*, never unparsed *inputs*.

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
`hypnogram`), falling back to the final page. Before rendering, the bottom 10% of
every page is painted white (`extract.redact_bottom_fraction`), because that
strip carries the interpreting physician's name and signature, which must not
reach the vision encoder. Check this against your own report layout before you
trust it. Another template may put identifiers somewhere else entirely, in which
case the redaction is doing nothing useful and you won't find out from the logs.

Each `.pt` holds the full `[num_patches, 128]` token sequence rather than a
pooled vector, because the pooler is trained downstream and Grad-CAM needs
per-patch tokens to map attributions back onto pixels.

At the end of the run the console prints which variables failed to match most
often. That output is worth reading. A regex that quietly returns `-1` for 40% of
reports is the likeliest thing to be wrong when you point this at a new site.

### 2. `train`

The stage trains `image` first, then `mm_fcn` starting from it.

`image` is an `AttentionClassifier` over document tokens alone. Its CAP pooler is
the pretrained document encoder for `mm_fcn`, and the same checkpoint is what
Grad-CAM attributions are taken through.

`mm_fcn` transplants `pooler.*` into `doc_pooler.*` from the image checkpoint and
keeps a frozen copy alongside it as a reference. The pooler itself stays
trainable, but an attention-drift MSE against that frozen twin, weighted by
`train.hparams.lambda_reg`, holds it near its pretrained behaviour. The point is
to let the document branch adapt without letting it collapse onto the tabular
one.

`tabular` needs no training at all, since TabPFN is refit per fold at inference.
`mm_icl` checkpoints come from the separate episodic-training experiment. Putting
either one in `train.targets` raises an error rather than quietly doing nothing.

Hyperparameter search is off by default. `train.tune.enabled: true` runs Optuna
over `train.tune.search_space`, scores each trial on mean CV AUROC, and then
retrains the winner. Nothing is written to disk during the search itself, so an
interrupted tuning run leaves no half-tuned weights behind.

Checkpoints land in `train.save_dir/{image_only,mm_fcn}/` under the names
`models.<name>.ckpt_template` expects, which is the same template `infer` reads
from.

### 3. `infer`

Predictions go to disk before anything is computed from them. Every metric, test,
table and figure is then rebuilt from those `.npz` files, which is why
`--from-cache` can reproduce the entire report on a laptop with no checkpoints
and no torch import.

What it produces:

```
results/
  predictions/   {model}_{horizon}_{cohort}_fold{k}.npz   <- y_true, y_prob
  tables/        metrics_*.csv, calibration.csv, thresholds.csv,
                 paired_ttest_internal.csv, delong_external.csv, sign_tests.csv,
                 prevalence_report.csv, *.tex
  figures/       fig1_roc_by_model, fig2_roc_by_horizon, fig3_calibration,
                 fig4_threshold_diagnostics, fig5_delta_auroc  (.png + .pdf)
  logs/          the full run log
  README.md      run report (this stage writes it; not this file)
```

Statistics: bootstrap CIs throughout; the corrected resampled paired k-fold
t-test (Nadeau and Bengio) for internal CV, since naive paired t-tests over
overlapping CV folds come out anticonservative; DeLong's paired test for the
external held-out set; Benjamini-Hochberg across the comparison family.

### 4. `explain`

The cooperative game has the 26 tabular variables plus one extra player,
`PSG_report`, standing for the whole document modality. Dropping that player
swaps the patient's document embedding for a background patient's, so its
Shapley value answers the question the manuscript asks: *how much did the report
itself contribute to this prediction?*

Stage 1 computes KernelSHAP (or permutation) Shapley values over an
interventional background of `n_background` medoids drawn from the fold's
training split.

Stage 1b computes pairwise Shapley interaction indices directly on the model,
through the same coalition value function: exactly, on a reduced game of the
top-`top_k` players, or by Monte Carlo over the full set. A tree surrogate is
available as an optional cross-check, and it always reports its fidelity to the
real model so you can see how much to believe it.

Stage 2 (`explain.cam: true`) produces Grad-CAM and native pooler attention over
the report image, taken through the image-only proxy so the map comes out
identical for both decoders.

Six self-checks run by default and land in `explain_selfcheck_*.csv`. The one
that matters most is `cache_parity`, which recomputes probabilities here and
compares them to the cached predictions from `infer`. If it passes, the
explanation describes the same model that produced the manuscript's numbers.

Cost scales as `patients × nsamples × n_background`, and the exact interaction
game adds `2^top_k` per patient on top of that, so run `--dry-run` before
committing to a job. Long runs are resumable (`explain.resume`) and shardable
across GPUs (`explain.shard` / `explain.n_shards`). Each shard writes to
`partial/`; when they have all finished, one final run with `shard: 0,
n_shards: 1` pools the results and produces the interactions and figures.

---

## Methodological commitments

These decisions are enforced in code rather than left to whoever runs the
pipeline.

Every internal fold, and every reconstruction of a fold's training support for
external inference, comes from the same call:
`StratifiedGroupKFold(n_splits=5).split(df, df[label], groups=df["ID"])`. It
doesn't shuffle, so it is deterministic without a `random_state`. `train.py`
imports `build_cohort` and `make_splits` *from* `inference.py`, which means the
folds a model trains on are the same objects it is later scored on. One
implementation, one place to check.

The cohort is built once as well: `dropna(label)`, then `label ∈ {0,1}`, then
`Date ≥ cohort.date_min`, applied identically to all four models so the
comparison is like-for-like. Setting `cohort.tabular_ignores_date_filter: true`
exempts the tabular baseline, which matches the cohort the original `tab_only.py`
used.

The operating point is never chosen on the data it is scored on. Youden's J is
selected on the fold *training* split, then applied to held-out data. The
external-optimal threshold appears in the tables too, labelled as the optimistic
bound it is (`eval.report_external_optimal`).

The mm_icl support set is explicit rather than implied. Internally, support is
that fold's training split; externally it is the entire internal cohort
(`eval.icl_external_support: full_internal`), and `fold_train` gives the older
per-fold behaviour. Whichever you pick gets recorded in `support_manifest.csv`.

Predictions are saved first, so every number in the report can be traced back to
the raw array it came from.

---

## Gotchas

**`num_heads`** is not inferable from a checkpoint. `d_model` is auto-detected at
load time, and a wrong value raises, since `strict=False` tolerates missing keys
but not shape mismatches. Head count is different: it changes computation without
changing parameter sizes, so a wrong `models.<name>.arch.num_heads` in
`config.yaml` loads silently and computes different attention.

**Legacy checkpoints.** Older weights stored the fusion gate as a bare
`gate_linear`, where the current layout is `gate.0.*`. `models.STATE_KEY_ALIASES`
renames them on load, and that is where future renames belong.

**`tabpfn_ckpt`** is deliberately not path-resolved. A relative path *containing a
separator* is resolved against `config.yaml`'s directory. A bare filename is left
alone so the `tabpfn` package can resolve it from its own model directory.

**`cam_prefix_tokens: 4`** is layout-specific. It is the number of ColQwen2 prompt
tokens (`<|im_start|>user\n<|vision_start|>`) preceding the image grid. Change the
encoder or its prompt template and the Grad-CAM overlay shifts relative to the
page. The log prints the token/grid arithmetic on every run; check it against a
report you can eyeball.

**Regex parsing** is site-specific. `extract.REGEX_PATTERNS` was written against
one particular set of vendor report templates, and a new site will need its own.

---

## Layout

```
config.yaml          where every path and hyperparameter is defined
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

`explain.py` imports `inference.py` directly instead of restating any cohort rule
or checkpoint path of its own, so the two always describe the same model.

## Citation
If you find this work useful, please cite the following paper:
```
Bo Kyu Choi*, Yoonhyeok Choi*, Woo-Seok Ha, Soomi Cho, Min Kyung Chu, Kyung Min Kim, Won-Joo Kim.
Development and External Validation of an Image–Tabular Multimodal Model Using Polysomnography Reports to Predict Long-Term Positive Airway Pressure Adherence.
In Preparation.
```
