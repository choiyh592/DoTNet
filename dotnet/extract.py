"""Stage 1 — turn raw PSG reports into the two artefacts every later stage needs.

    .docx  --LibreOffice-->  .pdf  --PyMuPDF-->  last-page .png  --ColQwen2-->  .pt
                               |
                               +--pdfplumber+regex-->  parsed_psg.csv

Outputs
    <extract.out_csv>                          one row per report, 26 PSG variables
    <embeddings.out_dir>/embedding_files/*.pt  per-report ColQwen2 token embeddings
    <embeddings.out_dir>/embedding_index.csv   image_name, image_path, embedding_file

The modelling CSV is produced by joining the parsed CSV to your outcome table on
the patient ID; it must end up with an `embedding_file` column pointing at the .pt
files (see README, "Data contract").
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
from pathlib import Path

import pandas as pd

# ======================================================================
# Regex dictionary. Patterns are tried in order; the first match wins and
# an unmatched variable is written as -1 (NOT NaN -- downstream code and the
# original study both treat -1 as "not reported by this vendor's template").
# The alternatives per key cover the different PSG report layouts in the cohort
# (pipe-delimited tables, CSV-ish exports, and plain text).
# ======================================================================
REGEX_PATTERNS = {
    "ID": [r"(?i)(?:Hospital\s*ID|PSG\s*Study\s*Number)\s*:\s*(?:\|\s*|\",\"|\")?([a-zA-Z0-9\-]+)"],

    # Demographics & questionnaires
    "Date": [r"Date\s*:\s*(?:\|\s*|\",\"|\")?([\d\/\-\s:]+)"],
    "SEX": [r"Sex\s*:\s*(?:\|\s*|\",\"|\")?(Male|Female|M|F)"],
    "AGE": [r"Age\s*:\s*(?:\|\s*|\",\"|\")?(\d+)"],
    "Height": [r"Height\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)\s*cm"],
    "Weight": [r"Weight\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)\s*kg"],
    "BMI": [r"BMI\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)", r"BMI\s*=\s*(?:\|\s*)?([\d\.]+)"],
    "ESS": [r"(?i)Epworth\s*sleepiness\s*scale\s*:\s*(?:\|\s*|\",\"|\")?(\d+)"],
    "SSS": [r"(?i)Stanford\s*sleepiness\s*scale\s*:\s*(?:\|\s*|\",\"|\")?(\d+)"],

    # Sleep architecture
    "REM_Episodes": [r"#\s*REM\s*Episodes:[\s\S]*?(?<!\d)(\d+)(?!\d)"],
    "TST": [r"Total\s*Sleep\s*Time\s*\(TST\)\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)"],
    "Total_Stage_N1_ratio": [r"Total\s*(?:Stage\s*)?N\s*[1I]\s*(?:Sleep)?\s*:.*?\"?([\d\.]+)\s*%"],
    "Total_Stage_N2_ratio": [r"Total\s*(?:Stage\s*)?N\s*2\s*(?:Sleep)?\s*:.*?\"?([\d\.]+)\s*%"],
    "Total_Stage_N3_ratio": [r"Total\s*(?:Stage\s*)?N\s*3\s*(?:Sleep)?\s*:.*?\"?([\d\.]+)\s*%"],
    "Total_Stage_R_ratio": [r"Total\s*(?:Stage\s*R|REM\s*Sleep)\s*:.*?\"?([\d\.]+)\s*%"],
    "WASO": [r"WASO\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)"],
    "Sleep_latency": [r"(?:Latency\s*to\s*)?Sleep\s*(?:latency|Onset)\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)"],
    "REM_sleep_latency": [r"(?:Latency\s*to\s*REM\s*Sleep|REM\s*sleep\s*latency)\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)"],
    "Sleep_Efficiency": [r"Sleep\s*Efficiency\s*\*?\s*:\s*(?:\|\s*|\",\"|\")?([\d\.]+)\s*%?"],

    # Indices & AHI
    "AHI_REM": [
        r"(?i)Index\s*of\s*All\s*Apn\.*\s*\+\s*Hyp\s*w/Ar\s*\+\s*(?:\|\s*)?(?:[\d\.]+|-)\s*(?:\|\s*)?([\d\.]+)",
        r"(?i)AHI\s*\(REM\)\s*:\s*(?:\|\s*)?([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*\|\s*[\d\.]+\s*\|\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:[^|]*\|\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:(?:.*?\",\"){4}\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:.*?\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?([\d\.]+)\"?",
    ],
    "AHI_supine": [
        r"(?i)Index\s*of\s*All\s*Apn\.*\s*\+\s*Hyp\s*w/Ar\s*\+\s*(?:\|\s*)?(?:[\d\.]+|-)\s*(?:\|\s*)?(?:[\d\.]+|-)\s*(?:\|\s*)?(?:[\d\.]+|-)\s*(?:\|\s*)?([\d\.]+)",
        r"(?i)AHI\s*\(Supine\)\s*:\s*(?:\|\s*)?([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*\|\s*[\d\.]+\s*\|\s*[\d\.]+\s*\|\s*[\d\.]+\s*\|\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:[^|]*\|[^|]*\|\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:(?:.*?\",\"){7}\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:.*?\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,+.*?\"?([\d\.]+)\"?",
    ],

    # O2 and event metrics
    "No_of_desatu": [
        r"(?i)#\s*of\s*Desaturations\s*(?:\|\s*)?([\d\.]+)",
        r"(?i)Total\s*[^:]*desaturations?\s*:\s*[\d\.]+\s*\|\s*[\d\.]+\s*\|\s*[\d\.]+\s*\|\s*([\d\.]+)",
        r"Total\s*[\$O_\{2\}\w\s]*desaturation\s*:(?:.*?\",\"){4}\s*([\d\.]+)",
        r"Total\s*[\$O_\{2\}\w\s]*desaturation\s*:.*?\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?([\d\.]+)\"?",
    ],
    "Min_O2_NREM": [
        r"(?i)Minimum\s*OSat\s*\(\%\)\s*\|\s*[\d\.]+\s*%?\s*\|\s*([\d\.]+)",
        r"(?i)Min\s*[^:]*Saturation\s*\(\%\)\s*[\d\.]+\s*\|\s*([\d\.]+)",
        r"Min\s*[\$O_\{2\}\w\s]*Saturation\s*\(\%\)(?:.*?\",\"){2}\s*([\d\.]+)",
        r"Min\s*[\$O_\{2\}\w\s]*Saturation\s*\(\%\).*?\"?[\d\.]+\"?\s*,\s*\"?([\d\.]+)\"?",
    ],
    "Min_O2_REM": [
        r"(?i)Minimum\s*OSat\s*\(\%\)\s*\|\s*[\d\.]+\s*%?\s*\|\s*[\d\.]+\s*%?\s*\|\s*([\d\.]+)",
        r"(?i)Min\s*[^:]*Saturation\s*\(\%\)\s*[\d\.]+\s*\|\s*[\d\.]+\s*\|\s*([\d\.]+)",
        r"Min\s*[\$O_\{2\}\w\s]*Saturation\s*\(\%\)(?:.*?\",\"){3}\s*([\d\.]+)",
        r"Min\s*[\$O_\{2\}\w\s]*Saturation\s*\(\%\).*?\"?[\d\.]+\"?\s*,\s*\"?[\d\.]+\"?\s*,\s*\"?([\d\.]+)\"?",
    ],
    "Arousal_index": [
        r"(?i)Total:\s*(?:\|\s*)?\d+\s*(?:\|\s*)?([\d\.]+)",
        r"(?i)arousal\s*index\s*\(?([\d\.]+)\)?",
    ],
    "AHI": [
        r"(?i)A/H\s*index\s*:\s*([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:\s*(?:[\d\.]+\s+){8}([\d\.]+)",
        r"(?i)A/H\s*INDEX\s*:[^\n]*?([\d\.]+)$",
    ],
    "O2_satu_nadir": [
        r"(?i)O[\s_]*2?\s*saturation\s*nadir\s*:\s*(?:\|\s*)?([\d\.]+)%?",
        r"(?i)SaO[\s_]*2\s*@\s*Nadir\s*:\s*[\d\.]+%?\s*[\d\.]+%?\s*(?:\|\s*)?([\d\.]+)%?",
    ],
    "snoring_index": [
        r"(?i)Snoring\s*index\s*:\s*(?:\|\s*)?([\d\.]+)%?",
        r"(?i)Total\s*Snores\s*:\s*(?:\|\s*)?\d+\s*(?:\|\s*)?([\d\.]+)",
    ],
}


# ======================================================================
# 1. DOCX -> PDF
# ======================================================================

def convert_docx_to_pdf(input_root: str, output_root: str, libreoffice_bin: str) -> None:
    """Recursively convert .docx to .pdf with headless LibreOffice, mirroring the tree."""
    print("\n--- STEP 1: DOCX -> PDF ---")
    if not os.path.exists(libreoffice_bin):
        raise SystemExit(f"LibreOffice not found at {libreoffice_bin} "
                         f"(set extract.libreoffice in config.yaml)")

    for root, _, files in os.walk(input_root):
        docx = [os.path.join(root, f) for f in files
                if f.endswith(".docx") and not f.startswith("~$")]
        if not docx:
            continue
        rel = os.path.relpath(root, input_root)
        outdir = os.path.join(output_root, rel)
        os.makedirs(outdir, exist_ok=True)
        print(f"  {rel}: {len(docx)} files")
        try:
            subprocess.run([libreoffice_bin, "--headless", "--convert-to", "pdf",
                            "--outdir", outdir, *docx],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            print(f"  LibreOffice error in {rel}: {e}")


# ======================================================================
# 2. PDF -> last-page image (redacted)
# ======================================================================

def extract_page_images(pdf_dir: str, img_out_dir: str, marker: str = "hypnogram",
                        redact_fraction: float = 0.10, dpi_scale: float = 2.0,
                        image_format: str = "png") -> None:
    """Render the summary page of each PDF, whiting out its bottom strip.

    The page is the last one containing `marker` (the hypnogram summary), falling
    back to the final page. The bottom `redact_fraction` is painted white because
    it carries the interpreting physician's name and signature -- identifiers that
    must not reach the vision encoder.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise SystemExit("PyMuPDF is required for image extraction: pip install PyMuPDF")

    print("\n--- STEP 2: PDF -> last-page images ---")
    os.makedirs(img_out_dir, exist_ok=True)
    pdfs = list(Path(pdf_dir).rglob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs under {pdf_dir}")

    for filepath in pdfs:
        try:
            doc = fitz.open(filepath)
            if doc.page_count == 0:
                doc.close()
                continue
            target = doc.page_count - 1
            for i in range(doc.page_count - 1, -1, -1):
                if marker in doc[i].get_text("text").lower():
                    target = i
                    break

            pix = doc[target].get_pixmap(matrix=fitz.Matrix(dpi_scale, dpi_scale))
            y = int(pix.height * (1.0 - redact_fraction))
            pix.set_rect(fitz.IRect(0, y, pix.width, pix.height), (255, 255, 255))

            clean = str(filepath).replace(os.sep, "_").replace(":", "")
            pix.save(os.path.join(img_out_dir, f"{clean}_last_page.{image_format}"))
            doc.close()
        except Exception as e:
            print(f"  failed {filepath.name}: {e}")
    print(f"  wrote images for {len(pdfs)} PDFs -> {img_out_dir}")


# ======================================================================
# 3. PDF -> CSV
# ======================================================================

def _clean_and_delimit(raw: str) -> str:
    """Normalise the O2 subscript glyphs and turn column gaps into `|` delimiters."""
    text = raw.replace("$O_{2}$", "O2").replace("O_{2}", "O2")
    return re.sub(r"[ ]{2,}", " | ", text)


def extract_data_from_pdf(pdf_path: Path) -> dict:
    import pdfplumber

    rec = {"File_Name": pdf_path.name, "File_Path": str(pdf_path)}
    full = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text(layout=True)
                if text:
                    full += _clean_and_delimit(text) + "\n"
        for var, patterns in REGEX_PATTERNS.items():
            rec[var] = -1
            for pat in patterns:
                m = re.search(pat, full, re.IGNORECASE)
                if m:
                    rec[var] = m.group(1).strip()
                    break
    except Exception as e:
        rec["Error"] = str(e)
    return rec


def parse_pdfs_to_csv(pdf_dir: str, output_csv: str) -> pd.DataFrame:
    print("\n--- STEP 3: PDF -> CSV ---")
    pdfs = list(Path(pdf_dir).rglob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs under {pdf_dir}")

    records = []
    for i, p in enumerate(pdfs, 1):
        if i % 50 == 0 or i == len(pdfs):
            print(f"  parsed {i}/{len(pdfs)}")
        records.append(extract_data_from_pdf(p))

    df = pd.DataFrame(records)
    cols = ["File_Name", "File_Path"] + [c for c in df.columns
                                         if c not in ("File_Name", "File_Path", "Error")]
    if "Error" in df.columns:
        cols.append("Error")
    df = df[cols]
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    miss = {c: int((df[c].astype(str) == "-1").sum()) for c in REGEX_PATTERNS}
    worst = sorted(miss.items(), key=lambda kv: -kv[1])[:5]
    print(f"  wrote {len(df)} rows -> {output_csv}")
    print(f"  most-often-unmatched variables: {worst}")
    return df


# ======================================================================
# 4. Images -> ColQwen2 embeddings
# ======================================================================

def embed_images(image_dir: str, out_dir: str, model_path: str = "vidore/colqwen2-v0.1",
                 device: str = "cuda") -> None:
    """Save one ColQwen2 token-embedding tensor per image, plus a lookup index.

    Each .pt holds the full [num_patches, 128] sequence, not a pooled vector --
    the cross-attention pooler is trained downstream and Grad-CAM needs the
    per-patch tokens to map back onto pixels.
    """
    import torch
    from PIL import Image
    from colpali_engine.models import ColQwen2, ColQwen2Processor

    print("\n--- STEP 4: images -> ColQwen2 embeddings ---")
    images = sorted(Path(image_dir).glob("*.png"))
    if not images:
        raise SystemExit(f"no PNGs in {image_dir}")

    emb_dir = Path(out_dir) / "embedding_files"
    emb_dir.mkdir(parents=True, exist_ok=True)

    processor = ColQwen2Processor.from_pretrained(model_path)
    model = ColQwen2.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map=device,
    ).eval()

    rows = []
    with torch.no_grad():
        for i, img_file in enumerate(images, 1):
            try:
                image = Image.open(img_file).convert("RGB")
                batch = processor.process_images([image]).to(model.device)
                emb = model(**batch)                      # [1, num_patches, 128]
                out = emb_dir / f"{img_file.stem}.pt"
                torch.save(emb.cpu(), out)
                rows.append({"image_name": img_file.name,
                             "image_path": str(img_file.resolve()),
                             "embedding_file": str(out.resolve())})
            except Exception as e:
                print(f"  failed {img_file.name}: {e}")
            if i % 50 == 0 or i == len(images):
                print(f"  embedded {i}/{len(images)}")

    index = Path(out_dir) / "embedding_index.csv"
    with open(index, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_name", "image_path", "embedding_file"])
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {len(rows)} embeddings; index -> {index}")


# ======================================================================
# Entry point
# ======================================================================

def run(cfg) -> None:
    e = cfg.extract
    if e.get("input_docx"):
        convert_docx_to_pdf(e.input_docx, e.pdf_dir, e.libreoffice)
    else:
        print(f"\n--- Skipping DOCX conversion; using existing PDFs in {e.pdf_dir} ---")

    extract_page_images(e.pdf_dir, e.image_dir, marker=e.page_marker,
                        redact_fraction=e.redact_bottom_fraction, dpi_scale=e.dpi_scale)
    parse_pdfs_to_csv(e.pdf_dir, e.out_csv)

    emb = e.embeddings
    if emb.enabled:
        embed_images(e.image_dir, emb.out_dir, model_path=emb.model, device=emb.device)
    else:
        print("\n--- Skipping embedding extraction (extract.embeddings.enabled: false) ---")

    print("\nExtraction complete. Join the parsed CSV to your outcome table and add an "
          "`embedding_file` column (see README, 'Data contract') before training.")
