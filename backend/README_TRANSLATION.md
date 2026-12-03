# Kachuwa Translation Backend

This backend analyses digital and scanned PDFs, translates text locally between
Nepali and English, and reconstructs the PDF while preserving its original
layout and visuals. It uses FastAPI, PyMuPDF, Tesseract OCR, PyTorch,
Transformers, and the `facebook/nllb-200-distilled-600M` model.

The full setup, architecture, and operational notes are in the repository
root [`README.md`](../README.md). This file summarizes the backend-specific
details.

## Quick start

```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-translation.txt
Copy-Item .env.example .env
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Tesseract OCR is required for scanned pages. Install it with `eng` and `nep`
language data and verify with `tesseract --list-langs`.

The first translation downloads the model (about 2.46 GB) and loads it into
RAM. The API stays responsive while analysis, inference, and reconstruction run
in background worker threads.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Health and upload-limit information |
| `GET` | `/api/translation/status` | Configured model/device/load state |
| `POST` | `/api/translation/text` | Translate plain JSON text |
| `POST` | `/api/translation/warmup` | Load the model explicitly |
| `POST` | `/api/pdf/extract` | Extract selectable PDF text |
| `POST` | `/api/pdf/translate` | Legacy synchronous text translation |
| `POST` | `/api/pdf/analyze` | Synchronous layout analysis |
| `POST` | `/api/pdf/jobs` | Start a layout-preserving translation job |
| `GET` | `/api/pdf/jobs/{id}` | Poll real job progress/results |
| `GET` | `/api/pdf/jobs/{id}/preview` | Render original/translated page PNG |
| `GET` | `/api/pdf/jobs/{id}/download` | Download reconstructed PDF |
| `GET` | `/api/pdf/jobs/{id}/layout` | Download layout JSON |

`POST /api/pdf/jobs` accepts multipart fields `file` and `direction`
(`ne_to_en` or `en_to_ne`). The job runs analysis → translation →
reconstruction. When translation fails, the job status is `failed`; the layout
and original extracted text remain available.

## Model and memory

- Model: `facebook/nllb-200-distilled-600M`
- Languages: `npi_Deva` ↔ `eng_Latn`
- Download: about 2.46 GB
- fp32 model RAM: about 2.4 GB, plus PyTorch/Python overhead
- Device: CPU by default
- CPU threads: `KACHUWA_TORCH_THREADS`, default min(4, logical CPUs / 2)
- Inference: serialized with a lock because the target CPU has only 2 physical
  cores

The model license is **CC-BY-NC-4.0** (non-commercial). Check the Hugging Face
model card before commercial deployment.

## Layout and translation behavior

- Digital pages use PyMuPDF span metadata; scanned/image-only pages use
  Tesseract OCR at 300 DPI with `nep+eng`. Per-page classification is
  `digital`, `scanned`, `mixed`, or `empty`.
- Digital text is normalized into `DocumentLayout` elements with stable IDs,
  bboxes, fonts, spans/lines, and original `content`.
- Element-level translation updates `translated_text`/status without changing
  IDs. Text is split at paragraph and sentence boundaries into chunks bounded by
  `KACHUWA_MAX_INPUT_TOKENS` (default 384). Pure target-language and
  numeric/punctuation-only chunks are preserved without inference.
- Reconstruction keeps the original page as background, redacts only translated
  digital text, covers translated OCR raster text with sampled background color,
  and reinserts translated text. Fitting is font-size-first: preserve the original
  size and wrap, expand the box horizontally then vertically into free space,
  tighten line spacing, and only then reduce the font. Upward shifts are capped to
  half the element height or 12 pt. Truncation is the explicit last resort.
- Expansion avoids neighbouring text, page margins, vertical/horizontal table
  rules and image rectangles. Warnings carry the page, element ID, original and
  final font size, original and adjusted bbox, reason and overlap status, and are
  classified as `layout-expanded`, `spacing-adjusted`, `minor-shrink`,
  `significant-shrink`, `unresolved` or `overlap`. Missing glyphs, font
  substitution, raster covering and image/vector changes are also reported.
- `GET /api/pdf/jobs/{id}/download` returns `application/pdf` with an attachment
  filename of `<original-stem>_translated.pdf`.
- Model loading is lazy. If loading or generation fails, original text is kept
  and the failure is reported in job status/warnings.

## Background jobs

Each job writes `original.pdf`, `layout.json`, `metadata.json`, and (on success)
`translated.pdf` under `KACHUWA_OUTPUT_DIR/<job_id>`. API responses expose only
the opaque `job_id` and relative endpoint URLs. Finished jobs are cleaned after
`KACHUWA_JOB_TTL_SECONDS` (default 2 hours); processing is bounded by
`KACHUWA_JOB_TIMEOUT_SECONDS` (default 1 hour). One job runs at a time by
default (`KACHUWA_MAX_CONCURRENT_JOBS=1`).

## Tests

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest -v
```

Real-model integration test:

```powershell
$env:KACHUWA_RUN_REAL_MODEL_TESTS="1"
.\venv\Scripts\python.exe -m pytest -m integration -s -v
```

The real test is skipped by default because it downloads/loads the checkpoint
and performs CPU inference.

## Replacing the model

Set `KACHUWA_TRANSLATION_MODEL` in `.env` (or the shell) to another compatible
NLLB checkpoint. The tokenizer must expose both `npi_Deva` and `eng_Latn`; the
engine refuses to silently substitute a different language. Larger checkpoints
need more RAM and CPU time. To use a different model family, implement the
`TranslationEngine` protocol in `app/services/translation_service.py`.
