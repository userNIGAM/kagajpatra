# Kachuwa

Kachuwa is a PDF-only Nepali ↔ English translation engine. It analyses selectable
digital PDF text with PyMuPDF, uses Tesseract OCR for scanned pages, translates
text locally with a real open-source neural model, and reconstructs the PDF on
top of the original page background. The goal is to preserve layout and visuals
while replacing only text that needs translation.

The project has a Next.js 15 / React 19 frontend and a FastAPI backend. Jobs are
processed in background threads, and job artifacts are stored under
`backend/storage/jobs` with a configurable TTL. No database, Redis, or Celery is
required.

## What it supports

- PDF upload up to **25 MB**.
- Layout-preserving translation jobs: upload → analyze → translate → reconstruct.
- Digital PDF text extraction with PyMuPDF span/font/bbox metadata.
- Scanned/image-only pages processed with **Tesseract OCR** (`nep+eng`, 300 DPI default).
- Mixed and multi-page PDFs with per-page classification (`digital`, `scanned`, `mixed`, `empty`).
- Exactly two translation directions:
  - `ne_to_en` — Nepali → English (`npi_Deva` → `eng_Latn`)
  - `en_to_ne` — English → Nepali (`eng_Latn` → `npi_Deva`)
- Original text preserved separately from translated text in layout JSON.
- Reconstructed PDF download, original/translated preview, layout JSON export, TXT copy/download.
- Machine-translated elements are shown side by side for human review; PDF download remains disabled until review is confirmed and critical layout checks pass.
- Real job progress and warnings (no fake progress bars).

## Not supported / known limitations

- Perfect layout preservation is best-effort. Complex forms, handwritten text, overlapping text layers, and heavily stylized PDFs may need manual review.
- OCR is raster-based: scanned text is removed with tightly padded word-region masks and sampled surrounding colors before translated text is inserted. Complex textures or graphics crossing a word region may still be affected; this is not inpainting.
- NLLB-200 distilled 600M is **CC-BY-NC-4.0** (non-commercial). Review license before commercial use.
- Translation can expand text. The reconstructor keeps the original font size first, wraps the text, expands the box horizontally/vertically into free space, tightens line spacing, then applies small font reductions; truncation is the explicit last resort.
- Non-horizontal text is retained in its original orientation and reported as untranslated; the current text reconstruction path only replaces horizontal text.
- Table preservation is structural/visual rather than semantic: vector rules and fills are retained, but cell relationships and nested tables are not reconstructed as editable tables.
- No permanent user accounts/database. Job artifacts are temporary and cleaned by TTL.

## Layout validation and regression tests

Every reconstructed job includes a structured PDF validation report in its job
status and layout JSON. It records page count and geometry, text element/block
counts, critical number/contact checks, translated-text presence, image/vector
counts, and text bounding-box comparisons. Bounding-box detail is capped at 250
matched elements for response size; per-page average and maximum alignment-anchor
shifts are still reported, so longer wrapped text does not falsely count its
increased width as a position shift.

Reconstruction adjustments are also counted: font reductions, expanded boxes,
truncation, detected overlaps, and possible clipping. Issues are classified as
critical, warning, or informational. Critical text, numeric/contact, page
geometry, readability, glyph, clipping, or unresolved reconstruction failures
prevent a job from becoming downloadable. Warnings such as missing graphics or
overlaps remain visible in the result panel and exported layout.

The deterministic synthetic regression suite covers simple styled text, vector
tables (including a nested-grid fixture), four-page mixed geometry and a rotated
page, scanned-page reconstruction with mocked OCR, mixed text/images/contacts,
and two-column/rotated-watermark formatting. It tests the existing translation
to layout wiring with a fixture translator; it does not assert NLLB translation
quality. The API suite additionally exercises actual Tesseract English and
Nepali OCR when those language packs are installed (otherwise those tests skip).

Run backend tests from `backend`:

```powershell
.\venv\Scripts\python.exe -m pytest -q -rs
```

The NLLB model remains lazy-loaded and shared as a singleton, translation text
is chunked to model token limits, and OCR runs one page at a time. PDF parsing
and reconstruction still operate on the whole uploaded document in memory;
uploads are capped at 25 MB, but no large-document memory benchmark has been
performed. Visual/layout checks are best-effort heuristics: image/vector counts
and table-like region detection do not establish semantic equality, and
font-specific visual differences need human review.

## Architecture

```text
Browser (Next.js 15)
  │  multipart PDF + direction
  ▼
FastAPI
  ├─ POST /api/pdf/analyze         -> layout JSON (sync)
  ├─ POST /api/pdf/jobs            -> create background job (202)
  ├─ GET  /api/pdf/jobs/{id}       -> real progress/status
  ├─ GET  /api/pdf/jobs/{id}/preview|download|layout
  ├─ layout_service.py             -> digital spans + OCR normalization
  ├─ translation_service.py        -> element-level NLLB translation
  ├─ reconstruction_service.py     -> redact/cover original text, insert translated text
  └─ job_service.py                -> per-job files, metadata, TTL cleanup
```

Key backend files:

| File | Purpose |
| --- | --- |
| `backend/app/main.py` | FastAPI app, CORS, health/root routes |
| `backend/app/config.py` | Environment-driven settings |
| `backend/app/services/pdf_extractor.py` | PDF validation and extraction |
| `backend/app/services/ocr_service.py` | Tesseract OCR, 300 DPI, bbox mapping |
| `backend/app/services/layout_service.py` | Unified layout JSON and page classification |
| `backend/app/services/translation_service.py` | NLLB engine, chunking, element/layout translation |
| `backend/app/services/reconstruction_service.py` | Layout-preserving PDF reconstruction |
| `backend/app/services/job_service.py` | Background jobs, storage, preview/download |
| `backend/app/routes/pdf_routes.py` | Extract/analyze/jobs/preview/download/layout |
| `backend/app/routes/translation_routes.py` | Text translation/status/warmup |
| `backend/tests/` | Unit/API tests and gated real-model test |

## Model choice

The default model is **`facebook/nllb-200-distilled-600M`**.

Why this model:

- One checkpoint supports both `npi_Deva` (Nepali) and `eng_Latn` (English), so
  there is no need to load two directional models.
- It is compatible with CPU inference and with the installed
  `transformers==5.24.1`.
- The download is about **2.46 GB** and fp32 inference needs roughly **2.4 GB
  of model RAM**, plus Python/PyTorch overhead. That fits the target machine
  (Dell Inspiron i5-7200U, 2 cores / 4 threads, Intel HD 620, ~11 GB available
  RAM) without loading multiple large checkpoints.
- It produces substantially better translations than dictionary or rule-based
  approaches and is a genuine sequence-to-sequence model.

Important limitation: NLLB-200 is released under **CC-BY-NC-4.0**, which is a
non-commercial license. Review the model license before commercial deployment.
IndicTrans2 is an MIT-licensed alternative, but it uses separate directional
checkpoints and its toolkit/preprocessing compatibility needs to be verified
before switching. HPLT v2.0 Nepali-English checkpoints are distributed in Marian
format; the built-in `hplt` provider reports them as unavailable until they are
converted to Hugging Face format. Neither alternative is selected silently, and
neither is quality-certified without a reviewed benchmark corpus.

### Conservative Nepali-to-English behaviour

Script detection is not language detection. During `ne_to_en` conversion, each
element is classified using Nepali function words, lexicon, inflectional
suffixes, and Hindi counter-evidence. Elements without enough Nepali evidence
(for example a standalone name, a Hindi quotation, or a short ambiguous label)
are preserved in the original script and counted as
`ambiguous_language_elements` in the job analysis. English and numeric content
is protected. This trades some recall for a much lower risk of translating a
name or another language as Nepali. Deliberately preserved elements are
reported as informational validation notes (`ambiguous_language_preserved`),
not as failed translations, so they do not block the download or mark the job
critical.

Known administrative field labels (`पत्र संख्या`, `मिति`, `नाम`, `विषय`,
`सन्दर्भ`, and similar) are rebuilt deterministically when the value is only
digits, dates, identifiers, or Latin text. This keeps structured values intact
and avoids a very short line being replaced by a hallucinated sentence.

### Signature handling

A detected signature widget, or a signature/signatory label with adjacent ink,
is replaced with the literal `[signature]` only when its confidence meets
`KACHUWA_SIGNATURE_AUTO_REPLACE_MIN_CONFIDENCE` (default `0.85`). Lower-confidence
candidates are reported as `uncertain` and left untouched. Printed names,
signature labels, stamps, logos, and ordinary handwriting are preserved; the
visible signature region is redacted selectively. Redaction removes compact ink
inside the accepted region, but keeps a larger crossing drawing (such as a table
border) intact and warns for review. Intentionally removed signature ink is not
reported as missing page artwork.

The engine is lazy-loaded. The API and all mocked tests can start without
PyTorch; the model is loaded on the first translation (or by the warmup route).

On Windows without Developer Mode, Hugging Face cannot create symlinks and may
keep both a cached blob and a snapshot copy, so the cache can use roughly double
the checkpoint size. Enable Developer Mode or run the downloader as an
administrator if disk space is tight.

## Requirements

- Python 3.11+ (verified with Python 3.13.17)
- Node.js 20.9+ and npm (the frontend `package.json` declares `<23`; build was verified on Node 26.x but use a supported Node LTS for production)
- **Tesseract OCR** installed with `eng` and `nep` language data
- About 3 GB of free disk space for the model and Python dependencies; up to
  roughly 6 GB if the Windows Hugging Face cache duplicates the model blob
- About 3–4 GB of free RAM while translating
- No NVIDIA GPU required; CPU is the default

## Setup

All commands below assume the project directory:

```powershell
cd C:\Users\nigam\Downloads\programmingground\Next.js\kachuwa\Kajagpatra
```

### 1. Backend virtual environment

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Installing with `.\\venv\\Scripts\\python.exe -m pip ...` also works without
activating the environment.

### 2. Translation dependencies (CPU PyTorch)

Install the CPU wheel first on Windows, then the translation requirements:

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-translation.txt
```

### 3. Install Tesseract OCR

Install Tesseract and ensure language packs include `eng` and `nep`.

- Windows default path used by config: `C:\Program Files\Tesseract-OCR\tesseract.exe`
- Verify:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```

If installed elsewhere, set `KACHUWA_TESSERACT_CMD` in `backend/.env`.

### 4. Download the model

The first translation downloads the checkpoint automatically. To download it
ahead of time:

```powershell
.\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('facebook/nllb-200-distilled-600M', allow_patterns=['*.json','*.model','*.bin','*.txt']))"
```

The cache is normally under:

```text
C:\Users\<you>\.cache\huggingface\hub\models--facebook--nllb-200-distilled-600M
```

After the download, set `KACHUWA_TRANSLATION_LOCAL_FILES_ONLY=1` if you want to
avoid any network check at load time.

### 5. Backend configuration

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

The defaults are already suitable for CPU use. `backend/.env` is loaded
automatically when the backend starts. Edit it only if you need to change the
model, OCR, reconstruction, job cleanup, or CORS settings.

### 6. Start the backend

From `backend`:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Useful URLs:

- API docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/api/health>
- Model status: <http://127.0.0.1:8000/api/translation/status>

For development with auto-reload:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 7. Frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>.

The frontend reads `NEXT_PUBLIC_API_URL` from `frontend/.env.local`:

```text
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

## Translate your own PDF

1. Start the backend and frontend using the commands above.
2. Open <http://localhost:3000> and choose a PDF (up to 25 MB).
3. Select `Nepali → English` or `English → Nepali`.
4. Click **Analyze** to inspect page classification, OCR confidence and warnings,
   or click **Translate** to run the full job.
5. Watch the real stage/progress. When the job completes, use the preview tabs,
   click **Download Translated PDF**, download `layout.json`, or copy/download the
   translated text.
6. Review warnings for low OCR confidence, font shrink/truncation, overlap,
   raster covering, or visual-preservation notes. Complex forms, stamps and
   dense tables are the most likely places to need manual adjustment.

## API

### `GET /api/health`

Returns service health and the PDF upload limit.

### `GET /api/translation/status`

Returns the configured model, device, dtype, whether it is loaded, supported
directions, and the active generation limits. It does not load the model.

### `GET /api/translation/verification/status`

Returns whether optional verification is enabled, the selected provider/model,
and whether the provider is configured. It does not load a local verifier.

### `POST /api/pdf/extract`

Multipart form field: `file` (PDF).

Returns the original filename, page count, combined extracted text, per-page
text, OCR flags, and warnings.

### `POST /api/pdf/translate`

Legacy synchronous text-only translation. Multipart fields `file` and
`direction`. It does not reconstruct a PDF; use `/api/pdf/jobs` for that.

### `POST /api/pdf/analyze`

Synchronous layout analysis without translation/reconstruction.

Multipart form fields:

- `file` — PDF
- `direction` — optional `ne_to_en` or `en_to_ne`
- `enable_ocr` — optional boolean (default `true`)

Returns a normalized layout document:

- `document_id`, `filename`, `total_pages`, `text_elements`
- `pages[]` — page type/source, dimensions, rotation, OCR confidence, warnings
- `pages[].elements[]` — stable IDs (`p1-e1`), content, bbox, font, spans/lines,
  translation status (pending), confidence
- `coordinate_space` — `unrotated_pdf_points`

### `POST /api/pdf/jobs`

Starts a background layout-preserving translation job. Multipart fields `file`
and `direction` (`ne_to_en` or `en_to_ne`). Returns HTTP `202` immediately with
the job status and `job_id`.

### `GET /api/pdf/jobs/{job_id}`

Returns real progress and results. Optional `include_text=false` omits bulk text
during polling.

Includes:

- `status` — `queued`, `analyzing`, `translating`, `reconstructing`,
  `completed`, `failed`, or `cancelled`
- `stage`, `message`, `progress` (%), `pages_processed`, `total_pages`,
  `elapsed_seconds`
- `analysis` — digital/scanned/mixed/empty pages, OCR pages, mean OCR confidence
- `translation` — counts, model/provider, elapsed time, error
- `translation.review_status` — `not_required`, `required`, or `reviewed`;
  each review item retains its element ID, source text, original box,
  machine translation, editable translation, and `pending` / `accepted` /
  `corrected` status.
- `reconstruction` — inserted/skipped elements; expanded, font-reduced,
  spacing-adjusted, shifted, truncated and overlapping element counts; image /
  vector preservation counts; output size
- `pages[]` — original/translated text per page, OCR confidence, warnings
- `original_text`, `translated_text`, `warnings`, `error`
- `download_url`, `layout_url`, `preview_url` (relative API URLs only; no
  filesystem paths)

### `GET /api/pdf/jobs/{job_id}/preview`

Query: `page` (1-based), `source` = `auto` | `original` | `translated`.
Returns a PNG rendered by the backend.

### `GET /api/pdf/jobs/{job_id}/download`

Downloads the reconstructed PDF with translated text in place as
`application/pdf` with an `attachment` content disposition. The filename is
`<original-stem>_translated.pdf`. Returns HTTP `409` until the job is complete,
critical PDF checks pass, and required human translation review is confirmed.

### `POST /api/pdf/jobs/{job_id}/review`

Rebuilds and revalidates the PDF after every translated element has been
accepted or corrected. Translation review and PDF layout validation are
separate: recording review never overrides critical layout errors.

### `POST /api/pdf/jobs/{job_id}/review/items/{element_id}/accept`

Marks one machine translation as accepted without changing its source text,
element ID, or original bounding box.

### `PUT /api/pdf/jobs/{job_id}/review/items/{element_id}`

Accepts JSON `{"translated_text": "..."}`. Saves the correction against that
element ID, preserves the source and original box, then rebuilds and revalidates
the PDF. Missing elements, truncation, overlaps, or other critical validation
errors continue to block download.

### `GET /api/pdf/jobs/{job_id}/layout`

Downloads the layout JSON with original and translated text plus element
geometry.

### `POST /api/translation/text`

JSON body:

```json
{
  "text": "नमस्ते संसार।",
  "direction": "ne_to_en"
}
```

This is useful for evaluating model quality without a PDF.

### `POST /api/translation/warmup`

Loads the model without uploading a document. Returns the model status, or
HTTP `503` if loading fails.

## Layout and translation behavior

- Each page is classified independently (`digital`, `scanned`, `mixed`, `empty`).
  Substantive digital text is used directly; OCR is only used when the page has
  no usable text layer, avoiding duplicate extraction.
- Digital elements use PyMuPDF blocks/lines/spans. Same-row table cells separated
  by wide gaps are split into separate elements so translations do not flow
  across borders.
- Scanned pages are rendered at the configured DPI and processed with Tesseract
  (`nep+eng`, PSM 3 by default). Low-effective-resolution pages may receive a
  grayscale/contrast enhancement pass; the original OCR result is retained if
  enhancement materially reduces word coverage. Orientation correction is
  applied only when Tesseract's orientation confidence meets the configured
  threshold. Word confidence and source-pixel/PDF-coordinate boxes are retained
  and grouped into lines.
- Element IDs are stable (`p<page>-e<n>`). Translation updates `translated_text`
  and status but never replaces `content`.
- Long text is split at paragraph and sentence boundaries, translated in order,
  and reassembled. Pure target-language and numeric/punctuation-only content is
  preserved without model inference.
- Model inference is serialized so concurrent jobs do not race the tokenizer.
- Original text is retained on every failure path. If the model cannot load, a
  job fails with a clear error and the layout/original text remains available.
- Reconstruction uses the original PDF as the page background and redacts only
  translated digital text. Images and vector graphics are left intact. OCR text
  pixels are covered with per-word regions using sampled surrounding colors;
  complex backgrounds remain a limitation.
- Translated text is inserted with a Unicode/Devanagari font. Fitting is
  font-size-first: keep the original size and wrap, expand into free horizontal
  and vertical space, tighten line spacing, then apply minor/significant font
  reductions. Upward shifts are capped to half the element height or 12 pt.
  Truncation happens only when the text still cannot fit at the minimum size,
  and the full translation stays in the layout JSON/TXT output.
- Expansion respects neighbouring text, page margins, vertical table rules,
  horizontal rules, and image rectangles. Devanagari line metrics are tolerated
  instead of being reported as false expansions.
- Layout warnings include the page, element ID, original and final font size,
  original and adjusted bounding box, reason, and overlap status. They are
  classified as `layout-expanded`, `spacing-adjusted`, `minor-shrink`,
  `significant-shrink`, `unresolved`, or `overlap`. Font substitution, missing
  glyphs, raster covering, and image/vector changes are also reported in
  `warnings`.

CPU performance depends on page length and `KACHUWA_NUM_BEAMS`. Default is beam
size 2. Faster, lower-quality output:

```powershell
$env:KACHUWA_NUM_BEAMS="1"
```

## Tests

```powershell
cd backend
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest -v
```

Real-model integration test (downloads/loads the checkpoint):

```powershell
$env:KACHUWA_RUN_REAL_MODEL_TESTS="1"
$env:KACHUWA_TRANSLATION_LOCAL_FILES_ONLY="1"
$env:HF_HUB_OFFLINE="1"
.\venv\Scripts\python.exe -m pytest -m integration -s -v
```

The fast suite covers:

- both translation directions and invalid directions;
- chunking, paragraph boundaries, and mixed-script handling;
- digital and scanned Nepali/English, mixed, multi-page, table, rotated, logo, stamp, signature, and overflow PDFs;
- analysis and background job lifecycle (create, poll, preview, download, layout);
- font-size-first fitting (original size, horizontal/vertical expansion, compact
  spacing, minor/significant shrink, truncation), table-rule and image
  containment, capped upward shifts, and warning categories;
- translated-download filename, PDF content type, and attachment disposition;
- invalid, encrypted, empty, and queued-before-complete cases;
- original-text preservation when translation fails;
- a gated real NLLB translation in both directions.

## Quality and review tooling

Two offline review tools live in `backend/tools/`. Neither runs during a normal
conversion.

`benchmark_translation.py` compares a configured provider with a JSON reference
file and reports protected-value and terminology checks. A report is labelled
**EXPLORATORY ONLY** unless the reference file is marked `"reviewed": true`, so an
unreviewed or synthetic corpus can never be presented as a model ranking.

```powershell
cd backend
.\venv\Scripts\python.exe -m tools.benchmark_translation `
  --reference tools/reference_example.json --run --output report.json
```

`compare_pdfs.py` renders the original and translated pages, masks translation
boxes from the layout JSON, and reports pixel differences outside the text
regions (images, stamps, logos, rules, and geometry). It saves diff PNGs and
never claims exact visual preservation.

```powershell
.\venv\Scripts\python.exe -m tools.compare_pdfs `
  original.pdf translated.pdf --layout layout.json `
  --diff-dir diffs --report visual-report.json
```

## Configuration reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `KACHUWA_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed frontend origins |
| `KACHUWA_MAX_PDF_BYTES` | `26214400` | Upload limit (25 MB) |
| `KACHUWA_TRANSLATION_PROVIDER` | `nllb` | `nllb`, `hplt`, or `indictrans2`; never substituted silently |
| `KACHUWA_TRANSLATION_MODEL` | `facebook/nllb-200-distilled-600M` | Hugging Face model id |
| `KACHUWA_TRANSLATION_DEVICE` | `cpu` | `cpu` or a CUDA device |
| `KACHUWA_TRANSLATION_DTYPE` | `float32` | `float32`, `float16`, `bfloat16`, `auto` |
| `KACHUWA_TRANSLATION_QUANTIZE` | `none` | `int8`/`dynamic` for optional quantization |
| `KACHUWA_MODEL_CACHE_DIR` | HF default | Model cache location |
| `KACHUWA_MAX_INPUT_TOKENS` | `384` | Source chunk token budget |
| `KACHUWA_MAX_NEW_TOKENS` | `768` | Maximum generated tokens per chunk |
| `KACHUWA_NUM_BEAMS` | `2` | Beam search width; `1` is fastest |
| `KACHUWA_NO_REPEAT_NGRAM_SIZE` | `3` | Repetition guard; `0` disables |
| `KACHUWA_TORCH_THREADS` | min(4, logical CPUs / 2) | PyTorch CPU threads |
| `KACHUWA_TRANSLATION_LOCAL_FILES_ONLY` | `0` | Require an already-cached model |
| `KACHUWA_WARMUP_ON_STARTUP` | `0` | Load the model in a background thread at startup |
| `KACHUWA_TESSERACT_CMD` | Windows Tesseract path if present | Tesseract executable |
| `KACHUWA_OCR_LANG` | `nep+eng` | Tesseract language data |
| `KACHUWA_OCR_DPI` | `300` | OCR render resolution |
| `KACHUWA_OCR_PSM` | `3` | Tesseract page segmentation mode |
| `KACHUWA_OCR_MIN_CONFIDENCE` | `40` | Low-confidence warning threshold (%) |
| `KACHUWA_OCR_PREPROCESS` | `1` | Enable conditional low-resolution enhancement |
| `KACHUWA_OCR_PREPROCESS_LOW_DPI` | `150` | Effective-DPI threshold for enhancement |
| `KACHUWA_OCR_DETECT_ORIENTATION` | `1` | Enable confidence-gated Tesseract orientation detection |
| `KACHUWA_OCR_ORIENTATION_MIN_CONFIDENCE` | `10` | Minimum OSD confidence for rotation correction |
| `KACHUWA_SIGNATURE_AUTO_REPLACE_MIN_CONFIDENCE` | `0.85` | Minimum confidence before a signature candidate is redacted and replaced with `[signature]` |
| `KACHUWA_MIN_DIGITAL_TEXT_CHARS` | `20` | Below this, pages are treated as scanned/sparse |
| `KACHUWA_TRANSLATION_BATCH_SIZE` | `1` | Consecutive element batch size (1 = one call per element) |
| `KACHUWA_RECONSTRUCTION_MIN_FONT_SCALE` | `0.55` | Minimum shrink factor before truncation |
| `KACHUWA_RECONSTRUCTION_MIN_FONT_SIZE` | `6` | Absolute minimum inserted font size (pt) |
| `KACHUWA_NEPALI_FONT` | auto-detected | Devanagari font file (Nirmala/Noto/Mangal) |
| `KACHUWA_NEPALI_BOLD_FONT` | auto-detected | Bold Devanagari font file |
| `KACHUWA_LATIN_FONT` | built-in Helvetica | Optional custom Latin font |
| `KACHUWA_OUTPUT_DIR` | `backend/storage/jobs` | Job output directory |
| `KACHUWA_JOB_TTL_SECONDS` | `7200` | Cleanup age for finished jobs |
| `KACHUWA_JOB_TIMEOUT_SECONDS` | `3600` | Maximum processing time per job |
| `KACHUWA_MAX_CONCURRENT_JOBS` | `1` | Worker limit (CPU-friendly default) |
| `KACHUWA_VERIFICATION_ENABLED` | `0` | Opt in to remote Gemini checks for both translation directions |
| `KACHUWA_VERIFICATION_PROVIDER` | `gemini` | Remote Gemini verifier only |
| `KACHUWA_VERIFICATION_MODEL` | `gemini-3.8-flash` | Exact Gemini model ID; no automatic fallback |
| `KACHUWA_VERIFICATION_API_KEY` | unset | Backend-only Google AI Studio API key |
| `KACHUWA_VERIFICATION_BATCH_SIZE` | `4` | Elements per sequential Gemini request (capped at 8) |
| `KACHUWA_VERIFICATION_TIMEOUT_SECONDS` | `45` | Per-request timeout |
| `KACHUWA_VERIFICATION_MIN_CONFIDENCE` | `0.85` | Minimum verifier confidence before applying safe corrections |

Gemini verification is off unless explicitly enabled. To keep usage free, use a
Google AI Studio project with no paid billing account linked; the API does not
provide a request flag that forces free billing. Quota, network, invalid JSON,
or model-availability failures preserve the NLLB result and do not stop PDF
creation. Initial NLLB text and verification results remain separately saved.
Legal text and uncertain corrections remain for human review. See
[`backend/README_TRANSLATION.md`](backend/README_TRANSLATION.md#optional-gemini-verification)
for setup and the `gemini-3.1-flash-lite` alternative evaluation.

## Replacing the model

The translation engine reads `KACHUWA_TRANSLATION_MODEL`, so a compatible NLLB
checkpoint can be swapped without changing the frontend:

```powershell
$env:KACHUWA_TRANSLATION_MODEL="facebook/nllb-200-1.3B"
```

That larger checkpoint needs substantially more RAM and CPU time. The service
validates that the tokenizer knows both `npi_Deva` and `eng_Latn` and refuses to
silently substitute another language.

To use a different model family, implement the `TranslationEngine` protocol in
`backend/app/services/translation_service.py` and return it from the service
factory. The engine must provide `ensure_loaded`, `count_tokens`, `translate`,
`status`, `provider_name`, and `model_id`.

## Troubleshooting

- **`Translation dependencies are not installed`** — install
  `requirements-translation.txt` inside `backend/venv`.
- **Model keeps reloading or takes a long time** — let the first download finish;
  use `KACHUWA_WARMUP_ON_STARTUP=1` to preload it.
- **Out of memory** — keep `KACHUWA_NUM_BEAMS=1`, do not run another large model
  at the same time, or use `KACHUWA_TRANSLATION_QUANTIZE=int8`.
- **Scanned PDF / OCR error** — verify Tesseract is installed, has `eng` and
  `nep` language data, and `KACHUWA_TESSERACT_CMD` points to it. OCR failure is
  reported per page; original digital text is still preserved.
- **Missing Devanagari font** — install Nirmala UI/Noto Sans Devanagari or set
  `KACHUWA_NEPALI_FONT` to a `.ttf`/`.otf` file. Reconstruction fails clearly
  instead of writing garbled text.
- **Text truncation/overlap** — inspect `warnings` and the layout JSON. Dense
  tables and labels are the most likely areas to need manual adjustment.
- **CORS error in the browser** — add the frontend origin to
  `KACHUWA_CORS_ORIGINS` and restart the backend.
- **Job expired** — finished jobs are removed after `KACHUWA_JOB_TTL_SECONDS`;
  start a new translation.

## License and attribution

The application code is part of this repository. The default model,
`facebook/nllb-200-distilled-600M`, is distributed under **CC-BY-NC-4.0** by its
publishers. Verify the model card and license before any commercial use.
