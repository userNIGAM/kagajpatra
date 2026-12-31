# Kajagpatra / Kachuwa — Detailed Project Information

> Complete technical reference for the codebase at
> `C:\Users\nigam\OneDrive\Desktop\programmingground\Next.js\kachuwa\Kajagpatra`.
> Generated from direct inspection of source, tests, docs, and runtime state.

---

## 1. What this project is

**Kachuwa / Kajagpatra** is a **PDF-only Nepali ↔ English translation and layout-preserving PDF reconstruction engine** with a Next.js web UI and a FastAPI backend.

The core promise: extract the original page content and geometry (digital text spans or Tesseract OCR for scanned pages), translate Nepali ↔ English locally with an open-source neural model (or import an externally reviewed translation package), then rebuild a PDF over the original page background so that only the intended text changes — preserving images, table rules, seals/stamps, existing English, signatures, page sizes, and rotations.

| Fact | Value |
|---|---|
| API title / version | `Kachuwa API` / `1.0.0` |
| Frontend package | `kachuwa-frontend` `1.0.0` (private) |
| Stack | Next.js 15 + React 19 + Tailwind CSS 4 (frontend); FastAPI + PyMuPDF + Tesseract + PyTorch/Transformers (backend) |
| Translation directions | Exactly two: `ne_to_en` (`npi_Deva` → `eng_Latn`) and `en_to_ne` (`eng_Latn` → `npi_Deva`) |
| Default model | `facebook/nllb-200-distilled-600M`, CPU, `float32` (~2.46 GB download, ~2.4 GB RAM); CC-BY-NC-4.0 (non-commercial) |
| Max upload | 25 MB (`26214400` bytes), enforced frontend and backend |
| Storage | Local filesystem only (`backend/storage/jobs/<32-hex-job-id>/`); **no database, Redis, Celery, or accounts** |
| Job artifacts | `original.pdf`, `translated.pdf`, `layout.json`, `metadata.json`; TTL cleanup |
| Source size | ~14,059 lines backend app Python (37 files); ~5,004 lines tests (16 files); ~555 lines tools; ~4,335 lines frontend (14 files) |
| Git state | 2 commits (`aa4a310`, `e3d362c`); substantial uncommitted work-in-progress including Phase 1 external translation packages and Phase 2A reconstruction safety guards |
| Verified runtimes | Python 3.13.17 (root `.venv`), pytest 9.2.0, Node v26.13.1, npm 12.2.3 |

---

## 2. Repository layout

```text
Kajagpatra/
├── .gitignore                         # cross-stack ignore template (243 lines)
├── README.md                          # main user/developer guide (655 lines)
├── PROJECT_INFO.md                    # this detailed reference
├── .venv/                             # Python 3.13 venv at repo root
├── backend/
│   ├── .env.example                   # all KACHUWA_* env knobs
│   ├── README_TRANSLATION.md          # deep backend/translation/validation guide
│   ├── requirements.txt               # core API + PDF deps
│   ├── requirements-dev.txt           # pytest + httpx
│   ├── requirements-translation.txt   # CPU torch + transformers stack
│   ├── pytest.ini                     # testpaths=tests, addopts=-q, marker: integration
│   ├── package-lock.json              # empty (0 bytes)
│   ├── venv/                          # secondary backend venv (untracked)
│   ├── storage/jobs/<job_id>/         # runtime job artifacts
│   ├── app/
│   │   ├── main.py, config.py, __main__.py
│   │   ├── routes/    pdf_routes.py, translation_routes.py,
│   │   │              translation_package_routes.py, openai_routes.py
│   │   ├── schemas/   layout_schema.py, translation_schema.py, pdf_schema.py,
│   │   │              translation_package_schema.py, openai_schema.py
│   │   └── services/  job_service.py, layout_service.py, ocr_service.py,
│   │                  reconstruction_service.py, translation_service.py,
│   │                  translation_models.py, verification_service.py,
│   │                  terminology_service.py, language_service.py,
│   │                  signature_service.py, pdf_extractor.py, pdf_encoding.py,
│   │                  translation_package_service.py,
│   │                  translation_import_service.py,
│   │                  legacy_nepali/{converter.py,maps/{himalb,kantipur,preeti,sagarmatha}.py,LICENSE}
│   ├── tests/         14 test modules + conftest.py + fixtures/sample_sentences.txt
│   └── tools/         benchmark_translation.py, compare_pdfs.py, reference_example.json
└── frontend/
    ├── .env.local / .env.local.example  # NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
    ├── package.json, package-lock.json, next.config.mjs, postcss.config.mjs, jsconfig.json, .nvmrc
    ├── app/           layout.js, page.js, globals.css
    ├── components/    Header.js, UploadPanel.js, ResultsPanel.js,
    │                  AnalysisPanel.js, JobResultsPanel.js
    └── lib/api.js     fetch client for backend endpoints
```

### Runtime code inventory (line counts, Python `splitlines()`)

| File | Lines | Responsibility |
|---|---:|---|
| `backend/app/services/job_service.py` | 2,702 | Job lifecycle, persistence, PDF validation gates, review flows, status/report builders |
| `backend/app/services/reconstruction_service.py` | 2,152 | Layout-preserving rebuild, font fitting, redaction, OCR/signature safety guards |
| `backend/app/services/translation_service.py` | 1,769 | NLLB engine, chunking, literal/terminology preservation, `TranslationService` |
| `backend/app/services/verification_service.py` | 936 | Optional Gemini semantic verification |
| `backend/app/services/terminology_service.py` | 841 | Bilingual terminology catalogues and context inference |
| `backend/app/services/layout_service.py` | 1,103 | PDF analysis, digital/OCR extraction, `DocumentLayout`, signature regions |
| `backend/app/services/ocr_service.py` | 511 | Tesseract rendering, preprocessing, orientation, word→line grouping |
| `backend/app/services/translation_models.py` | 417 | Optional HPLT / IndicTrans2 adapters, availability checks |
| `backend/app/services/translation_package_service.py` | 303 | Package v1.0 build, strict import validation, layout application |
| `backend/app/services/config.py` (`app/config.py`) | 302 | `Settings` dataclass, env parsing, font/Tesseract auto-detection |
| `backend/app/services/pdf_encoding.py` | 269 | Legacy Nepali font decoding, `DecodeStats`, `PageTextDecoder` |
| `backend/app/services/translation_import_service.py` | 172 | Job-level export/import/NLLB-independent reconstruction bridge |
| `backend/app/services/language_service.py` | 145 | Conservative Nepali/English/ambiguous script classifier |
| `backend/app/services/signature_service.py` | 144 | Evidence-based signature region detection |
| `backend/app/services/pdf_extractor.py` | 185 | Upload validation + in-memory PyMuPDF text extraction |
| `backend/app/routes/pdf_routes.py` | 439 | PDF extract/translate/analyze/jobs/review/preview/download endpoints |
| `backend/app/routes/translation_routes.py` | 82 | Text translation, model status, warmup, verification status |
| `backend/app/routes/translation_package_routes.py` | 56 | External translation package export/import/reconstruct endpoints |
| `backend/app/routes/openai_routes.py` | 37 | `GET /v1/models` discovery shim |
| `backend/app/schemas/layout_schema.py` | 419 | Layout + job status/validation/review/report schemas |
| `backend/app/schemas/translation_package_schema.py` | 91 | Package v1.0 and import schemas |
| `backend/app/main.py` | 114 | FastAPI app, CORS, routers, health/root, optional warmup |

---

## 3. Setup and running

### Requirements
- Python 3.11+ (verified 3.13.17); Windows, Linux, or macOS.
- Node.js 20.9+ / npm (`frontend/package.json` declares `>=20.9.0 <23`; build verified on Node 26.x).
- Tesseract OCR with `eng` and `nep` language data (Windows default `C:\Program Files\Tesseract-OCR\tesseract.exe`).
- ~3 GB disk for NLLB model (up to ~6 GB if Windows Hugging Face cache duplicates blobs without Developer Mode), 3–4 GB free RAM, CPU default.

### Backend
```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
# CPU-only PyTorch first so pip does not pull CUDA builds:
.\venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-translation.txt
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt   # for tests
Copy-Item .env.example .env
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
The first real translation lazily downloads `facebook/nllb-200-distilled-600M` (~2.46 GB). Set `KACHUWA_TRANSLATION_LOCAL_FILES_ONLY=1` only after the cache is complete, `KACHUWA_WARMUP_ON_STARTUP=1` to preload in a background thread, or call `POST /api/translation/warmup`.

Pinned dependencies:
- `requirements.txt`: `fastapi==0.165.0`, `uvicorn==0.55.0`, `python-multipart==0.0.34`, `pymupdf==2.2`, `pydantic==2.14.4`, `python-dotenv==1.2.4`, `pillow==13.0.0`, `pytesseract==0.3.13`.
- `requirements-translation.txt`: `torch==2.15.0`, `transformers==5.24.1`, `sentencepiece==0.2.3`, `huggingface_hub==2.5.0`, `safetensors==0.8.0`, `tokenizers==0.23.3`.
- `requirements-dev.txt`: `-r requirements.txt`, `pytest==9.2.0`, `httpx==0.29.0`.

### Frontend
```powershell
cd frontend
npm install
npm run dev   # http://localhost:3000
```
`frontend/.env.local` contains only `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000` (same fallback hardcoded in `frontend/lib/api.js`). `next.config.mjs` is empty — the browser calls the backend directly, so CORS is handled by `app/main.py`.

### Useful URLs
- Swagger docs: `http://127.0.0.1:8000/docs`
- Health: `/api/health` (alias `/health`)
- Endpoint discovery: `/`
- Model status: `/api/translation/status`, `/api/translation/verification/status`

---

## 4. Architecture and end-to-end pipeline

```text
Browser (Next.js 15 / React 19)
   │  POST /api/pdf/analyze  (sync layout preview)
   │  POST /api/pdf/jobs     (202 background job)
   │  GET  /api/pdf/jobs/{id} (polling: real stage + progress)
   ▼
FastAPI (app/main.py) ── CORS, 25 MB guarded multipart uploads, asyncio.to_thread
   │
   ├─ pdf_extractor.py / pdf_encoding.py / legacy_nepali   (legacy font glyph decoding)
   ├─ layout_service.py ──► ocr_service.py (Tesseract), language_service.py, signature_service.py
   │        └─ DocumentLayout (stable IDs p<page>-e<n>, unrotated PDF points)
   ├─ translation_service.py ──► NLLBEngine (lazy singleton, serialized CPU inference)
   │        ├─ chunk_text / reassemble_chunks, literal & terminology preservation
   │        └─ translation_models.py (optional HPLT / IndicTrans2, no silent substitution)
   ├─ verification_service.py (optional Gemini, disabled by default)
   ├─ reconstruction_service.py (PyMuPDF rebuild + Phase 2A safety guards)
   └─ job_service.py (orchestration, validation gates, persistence, TTL, review/rebuild)
   │
   └─ translation_package_service.py / translation_import_service.py (Phase 1 external path)
            └─ reconstruct_imported_job → reconstruction_service directly (NO NLLB/Gemini)
```

### Job stages and persistence
`POST /api/pdf/jobs` returns `202` with a 32-hex `job_id` and starts a background thread under a `BoundedSemaphore(max_concurrent_jobs=1)`. Stage progress anchors: analysis 2→30%, translation→75%, optional verification→82%, reconstruction→100%.

Each job directory (`KACHUWA_OUTPUT_DIR/<job_id>/`) holds `original.pdf`, `translated.pdf`, `layout.json`, `metadata.json`. Writes are atomic (temp file + replace). `_purge_expired` honors `KACHUWA_JOB_TTL_SECONDS=7200`; `_check_alive` enforces `KACHUWA_JOB_TIMEOUT_SECONDS=3600`.

### Core immutability rule
`element.content` (original extracted source text) is **never mutated** by `translation_service.translate_elements` or by `translation_package_service.apply_import_to_layout`. Translations, verification notes, statuses, and import decisions live in `translated_text`, `verification`, `translation_status`, and `layout.metadata`. Stable element IDs `p<page>-e<n>` are the sole association key — never array position or fuzzy text matching.

---

## 5. HTTP API reference

All heavy work runs in `asyncio.to_thread`. `_JOB_ID_PATTERN = ^[0-9a-f]{32}$`. Error mapping: `PDFTooLargeError`→413, `EncryptedPDFError`→422, `InvalidPDFError`→400, `JobNotFoundError`→404, `JobNotReadyError`→409, `JobTimeoutError`→504, other `JobError`→500.

### Registered in `app/main.py`

| Method & path | Request | Response / behavior |
|---|---|---|
| `GET /api/health`, `GET /health` | — | `{"status":"ok","service":"kachuwa","pdf_only":true,"max_pdf_mb":25}` |
| `GET /` | — | Discovery JSON listing endpoints |
| `POST /api/pdf/extract` | `file` (multipart) | `PDFExtractResponse`: in-memory text extraction, no disk write; `status` = `success`/`partial`/`no_selectable_text` |
| `POST /api/pdf/translate` | `file`, `direction` | Legacy synchronous `PDFTranslateResponse`; returns original text even if model fails; invalid direction→422 |
| `POST /api/pdf/analyze` | `file`, optional `direction`, `enable_ocr=true` | `LayoutAnalysisResponse` (`DocumentLayoutSchema`): page classification, OCR, element list, warnings; no translation/reconstruction |
| `POST /api/pdf/jobs` | `file`, `direction` | **202** `JobStatusResponse`; starts background translation job |
| `GET /api/pdf/jobs/{job_id}` | `include_text=true` | `JobStatusResponse`: real progress, stage, warnings, analysis/translation/reconstruction/report, text, URLs |
| `GET /api/pdf/jobs/{job_id}/layout` | — | `DocumentLayoutSchema` including `translated_text` |
| `POST /api/pdf/jobs/{job_id}/review` | — | Marks translation reviewed; `JobStatusResponse` |
| `POST /api/pdf/jobs/{job_id}/review/items/{element_id}/accept` | `element_id` 1–80 chars | Accept machine translation; `JobStatusResponse` |
| `PUT /api/pdf/jobs/{job_id}/review/items/{element_id}` | `JobTranslationCorrection` (`translated_text` 1–20000) | Saves human correction, rebuilds & revalidates PDF |
| `GET /api/pdf/jobs/{job_id}/preview` | `page>=1`, `source=auto\|original\|translated` | `image/png`, `Cache-Control: no-store`, max 2200 px |
| `GET /api/pdf/jobs/{job_id}/download` | — | `application/pdf`, `Content-Disposition` attachment, `no-store` |
| `GET /api/translation/status` | — | `TranslationModelStatus`; never triggers load/download |
| `POST /api/translation/text` | `TextTranslationRequest` (`text` 1–500000, `direction`) | `TextTranslationResponse` (quality/evaluation endpoint) |
| `POST /api/translation/warmup` | — | `TranslationModelStatus`; 503 on `ModelLoadError` |
| `GET /api/translation/verification/status` | — | `VerificationModelStatus`; no load |
| `GET /v1/models` | — | `OpenAIModelList`; configured local model only when available |

### Phase 1 external translation package routes (`translation_package_routes.py`)

Registered via `app.include_router(translation_package_router)` in `app/main.py` (fixed during this documentation pass; previously imported but omitted from `include_router`, making them 404 on the live app).

| Method & path | Request | Response / behavior |
|---|---|---|
| `GET /api/pdf/jobs/{job_id}/translation-package` | 32-hex `job_id` | Checksum-bound `TranslationPackageExport` JSON, `Cache-Control: no-store` |
| `POST /api/pdf/jobs/{job_id}/translation-import` | `package: dict` | Strict validation + apply; **200** if `status in {"applied","valid"}` else **422** |
| `POST /api/pdf/jobs/{job_id}/reconstruct-imported` | — | Completeness gate → `reconstruction_service.reconstruct_document` → PDF validation; **200** if `completed` else **422**; **never loads NLLB or Gemini** |

---

## 6. Data model and schemas

### `app/schemas/layout_schema.py` (419 lines)
- `FontSchema`: `name`, `size`, `color`, `flags`, `bold`, `italic`, `serif`, `mono`, `ascender`, `descender`.
- `SpanSchema` / `LineSchema`: text, bbox, font, direction, confidence `0–1`, `source_bbox_px`.
- `LayoutElementSchema`: `id`, `page_number`, `type`, `content`, `bbox`, `source` (`digital`/`ocr`), `font`, `confidence`, `alignment`, `block_number`, `line_number`, `translated_text`, `initial_translation`, `verification`, `translation_status`, `translation_error`, `direction`, `spans`, `lines`, `notes`, `detected_language`, `content_kind`, `classification_confidence`.
- `LayoutPageSchema`: dimensions, `rotation`, `page_type`, `source`, `elements`, digital/text/image area ratios, `image_count`, `drawing_count`, `ocr_used`, `ocr_confidence`, `ocr_languages`, `ocr_low_confidence_words`, `ocr_invalid_bbox_words`, `ocr_clipped_bbox_words`, `ocr_effective_dpi`, `ocr_preprocessing`, `ocr_rotation_correction`, `ocr_detected_language`, `signature_regions`, `warnings`.
- `DocumentLayoutSchema` / `LayoutAnalysisResponse`: `document_id`, `filename`, `total_pages`, `pages`, `direction`, `coordinate_space="unrotated_pdf_points"`, `created_at`, `text_elements`, `warnings`, `metadata`.
- `JobStatusResponse`: `status` (`queued|analyzing|translating|verifying|reconstructing|completed|failed|cancelled`), `stage`, `message`, `progress` `0–100`, `analysis`, `translation`, `reconstruction`, `report`, `translation_status`, `review_status`, `validation_status`, `pages`, `original_text`, `translated_text`, preview/download/layout availability and URLs.
- `JobPDFValidationSummary`: `status` (`passed|warning|critical`), critical values, numeric mismatch pages, bbox anchor shifts, overlap/clipping counts, image/drawing counts before/after, `issue_counts`, `issues` (`critical|warning|informational` with `code`, `message`, `page_number`, `element_id`), per-page summaries.
- `JobProcessingReport`: `report_version=1`, element/language/signature counts, translation/skipped/empty counts, `validation_status`, `critical_errors`, `output_pdf_generated`, `output_pdf_downloadable`, `output_pdf_size_bytes`, `processing_duration_seconds`, `peak_memory_bytes` (`"not_measured"`).

### Phase 1 package v1.0 (`app/schemas/translation_package_schema.py`, 91 lines)
`PACKAGE_SCHEMA_VERSION = "1.0"`.
- `TranslationPackageDocument`: `document_id`, `source_sha256`, `filename`, `page_count`, `created_at`, `package_schema_version`, `translation_direction`.
- `TranslationPackagePage`: `page_number`, `width`, `height`, `rotation`, `page_type` (`digital|scanned|mixed|empty`).
- `TranslationPackageElement`: `element_id`, `page_number`, `original_source_text`, `normalized_source_text`, `bbox`, `source`, `language_classification`, `element_type`, `reading_order`, `paragraph_group_id`, `table_cell`, `font`, `ocr_confidence`, `protected_value_flags`, `signature_graphic_classification`, `review_flags`, `translation_status`, `requires_translation`, `approved_translation`, `status_reason`.
- `TranslationImportEntry`: `element_id`, `status` (`translated|preserved|excluded|review_required|failed`), `translated_text`, `reason`, `reviewer`. Validator requires `translated_text` for `translated`, and a non-empty `reason` for `excluded`/`review_required`/`failed`. `preserved` forces `reason=""`.
- `TranslationPackageImport`: `document` + non-empty `elements`.

---

## 7. Services in detail

### 7.1 Upload & legacy decoding
- **`pdf_extractor.py`**: validates filename/size/encryption, reads in memory, extracts per-page selectable text and `requires_ocr` flags. Exceptions `PDFExtractionError`, `PDFTooLargeError`, `InvalidPDFError`, `EncryptedPDFError`.
- **`pdf_encoding.py` + `legacy_nepali/`**: decodes legacy ASCII-encoded Devanagari fonts (`MT\d+`, Preeti/Himalb/Kantipur/Sagarmatha) using `/Differences` glyph-name maps, character maps and **32 ordered post-rules**; `DecodeStats` tracks bad-ratio and script signals; `_sanitize` strips control characters.

### 7.2 Layout analysis (`layout_service.py`)
`analyze_pdf` validates upload → opens with PyMuPDF → per-page `_digital_elements` and `_ocr_elements` → `_infer_language` → `DocumentLayout`.
- Digital: `page.get_text("dict")` with legacy decoding, font/alignment inference, `text_area_ratio` / `image_area_ratio`; `min_digital_text_chars=20` triggers OCR for sparse digital pages.
- OCR: groups `OCRLine`s by `(block_num, par_num)`, median line height, `gap_threshold = max(18.0, median_height * 2.6)`, word splitting, table-gap detection, `_ocr_font_size`; detects signature regions.
- All coordinates normalized to **unrotated PDF points**; OCR pixel boxes are de-rotated to match.

### 7.3 OCR (`ocr_service.py`)
Exceptions `OCRError`, `OCRUnavailableError`, `OCRLanguageError`, `OCRPageError`; dataclasses `OCRWord`, `OCRLine`, `OCRPageResult`.
- Tesseract `--oem 3 --psm {ocr_psm}`, `image_to_data`, word→line grouping, confidence and warnings.
- Default 300 DPI, `nep+eng`, min word confidence 40 (Tesseract 0–100 scale).
- Orientation detection via `--psm 0` OSD (accepts only 0/90/180/270 with confidence ≥ `ocr_orientation_min_confidence`).
- Preprocessing (contrast/sharpness enhancement) only for low-resolution/low-contrast scans (`ocr_preprocess_low_dpi=150`).
- `_pixel_rect_to_pdf` maps pixel boxes back to unrotated page coordinates and flags clipped/invalid boxes.

### 7.4 Language classification & terminology
- **`language_service.py`**: Devanagari script alone is **not** Nepali — whole-word Nepali function words and inflectional suffixes are weighed against Hindi counter-evidence; uncertain short names/quotes return `ambiguous` and are preserved.
- **`language_service.should_translate_nepali`** is shared by `translation_service` and `translation_package_service`.
- **`terminology_service.py`**: `DEFAULT_TERMINOLOGY` (en→ne) and `DEFAULT_TERMINOLOGY_NE_EN` (ne→en), context inference (`budget`, `legal`, `project`, `admin`, …), exact phrase gating, digit transliteration, terminology prompt hints and metadata.

### 7.5 Translation (`translation_service.py`, `translation_models.py`)
- `DIRECTION_LANGUAGE_CODES = {"ne_to_en": ("npi_Deva","eng_Latn"), "en_to_ne": ("eng_Latn","npi_Deva")}` — explicit NLLB codes, never silent Hindi fallback.
- `NLLBEngine` is a lazy singleton with separate load lock and `_inference_lock` (serializes CPU inference to avoid `tokenizer.src_lang` races); configurable `num_beams=2`, `no_repeat_ngram_size=3`, `max_new_tokens=768`, `max_input_tokens=384`, `forced_bos_token_id`.
- `chunk_text` splits on paragraphs → sentences → oversized words to fit token limits; `reassemble_chunks` rejoins; mismatch raises.
- Literal preservation: emails, URLs, document IDs, phone numbers, numeric values (Nepali/Arabic digit conversion and numeric ranges), `Label: value` deterministic rebuild for safe admin labels (`पत्र संख्या`, `मिति`, `नाम`, `विषय`, `सन्दर्भ`) when values are digits/dates/IDs/Latin-only, avoiding NLLB hallucination.
- Ambiguous-language elements and non-horizontal text are preserved with notes (`[unsupported-orientation]`).
- `translation_models.py` exposes `check_availability`, `_LazySeq2SeqEngine`, `HPLTEngine`, `IndicTrans2Engine`, `UnavailableEngine`. Unknown or unconfigured providers are **reported, never silently substituted**.

### 7.6 Optional verification (`verification_service.py`)
- Disabled by default (`KACHUWA_VERIFICATION_ENABLED=0`). Gemini `generateContent` with structured JSON `translation`/`issues`/`confidence`/`status`.
- Direction-aware system instructions: no invented facts/legal terms/dates/amounts; preserve negation, names, numbers, currencies, identifiers; uncertain → `uncertain` with low confidence.
- Bounded batches (`verification_batch_size=4`, max 8), 128-entry cache, timeout 45 s, `verification_min_confidence=0.85` gate, optional `verification_unload_primary=True` to free NLLB RAM.
- Provider errors (429 quota/rate limit, 404 model unavailable, network, invalid JSON, duplicate/missing IDs) preserve the original translation with no model fallback. Gemini call results are stored separately from `initial_translation`.

### 7.7 PDF reconstruction (`reconstruction_service.py`)
Uses the original PDF as page background. Digital text is removed via `add_redact_annot(fill=None)` + `apply_redactions(images=NONE, graphics=NONE, text=REMOVE)`. Raster/OCR word regions are covered with sampled background color (`_PageRaster.sample_background`: 120 dpi render, 64-sample border-band median RGB, ignoring dark pixels `<32` luminance); **not inpainting**.

Font/text fitting:
- `_FontCatalog` requires a Devanagari-capable font; warns on up to 8 missing glyphs.
- `_fit_text` tries 12 font-size steps down to `max(min_font_size=6, original_size * min_font_scale=0.55)`, wider boxes, compact line height (≥1.05), avoids word splits, rejects overlaps `>0.5 pt²`, respects neighbors/margins/table rules/images, caps upward shift at half element height or 12 pt.
- Warning tags: `[minor-shrink]`, `[significant-shrink]`, `[spacing-adjusted]`, `[layout-expanded]`, `[unresolved]`, `[clipping]`, `[overlap]`, `[visual-overlap]`, `[missing-glyph]`.
- `_truncate_to_fit` exists but is **never called** — overflowing text produces warnings rather than silent truncation (full translated text remains in `layout.json` and TXT).
- Finalization: `subset_fonts()`, `tobytes(garbage=3, deflate=True)`; geometric checks on image/drawing counts, rotation, mediabox within 0.1 pt.

### 7.8 Job orchestration & validation (`job_service.py`)
`_validate_reconstructed_pdf` (lines 524–1212) checks the generated PDF against source layout and translations:
- **Critical**: `page_count_changed`, `page_missing`, `page_geometry_changed` (>0.1 pt), `translation_unchanged`, `translation_not_applied`, `original_text_remaining`, `bbox_unmeasured`, `missing_translated_text`, `text_out_of_page` (±0.5 pt), `critical_value_missing`, `numeric_values_changed`, `final_text_overlap`, `no_english_text`, `no_translated_text`.
- **Warnings**: `signature_replacement_missing`, `ocr_translation_unchanged`, `translation_skipped`, `unsupported_orientation`, `images_missing`, `vector_drawings_missing`.
- Severity map in `_merge_reconstruction_metrics`: `unresolved`/`clipping`/`missing-glyph`/`overlap` → critical; `visual-overlap`/`significant-shrink` → warning; `minor-shrink`/`layout-expanded`/`spacing-adjusted` → informational.
- Critical validation issues are surfaced in `report` and `validation_status` and shown in the UI, but a readable generated PDF remains downloadable; the only hard download block is when no valid translated PDF exists (`test_job_with_failed_elements_never_generates_download`).

---

## 8. Phase 1 — External translation package workflow

Goal: allow a human or external tool to translate/approve elements outside NLLB/Gemini, import the decisions with strict validation, and reconstruct the PDF **independently of both NLLB and Gemini**.

### Flow
1. `GET /api/pdf/jobs/{job_id}/translation-package` → `export_translation_package` builds a v1.0 package from the stored `DocumentLayout` and SHA-256 of `original.pdf`, containing `document`, `pages`, `elements`. Each element carries `reading_order`, `paragraph_group_id=f"p{page}-b{block}"`, `requires_translation`, `protected_value_flags` (`date_like`, `long_identifier`, `mixed_script`), `review_flags` (confidence `<0.6`, OCR confidence `<0.75`, ambiguous language), and normalized/original source text.
2. External translation produces a `TranslationPackageImport` keyed **only by `element_id`** with explicit `status` (`translated`, `preserved`, `excluded`, `review_required`, `failed`), `translated_text`, and `reason` for `excluded`/`review_required`/`failed`.
3. `POST /api/pdf/jobs/{job_id}/translation-import` → `validate_import_package` rejects: wrong schema version, document ID mismatch, source SHA-256 mismatch, direction mismatch, duplicate or unknown element IDs, missing required translations, unresolved `review_required`/`failed`, empty `translated_text`, missing exclusion `reason`, and non-preserved `preserved` reasons. `apply_import_to_layout` writes `translated_text`, `translation_status`, `notes`, and `layout.metadata["translation_import"]` **without touching `element.content`**.
4. `POST /api/pdf/jobs/{job_id}/reconstruct-imported` → `_completeness_report` gate (every source element accounted for; required Nepali elements approved; preserved/excluded explicit; numbers/identifiers consistent) → `reconstruction_service.reconstruct_document` → `_validate_reconstructed_pdf(..., require_translated_text=True)` → `_merge_reconstruction_metrics` → `_write_atomic`; marks job `completed` with provider recorded as `external-translation-package`.

### Proof of independence
`backend/tests/test_translation_package_import.py::test_import_and_reconstruct_without_nllb` monkeypatches `job_service.get_translation_service` to raise and still imports and reconstructs successfully.

### Current UI gap
`frontend/lib/api.js` has **no wrappers** for the three package endpoints and no export/import UI. The workflow is currently API/service-only.

---

## 9. Phase 2A — Scanned-PDF reconstruction safety guards

Problem diagnosed on the real one-page scanned birth certificate `C:\Users\nigam\Downloads\janmadarta.pdf` (SHA-256 `adc9f752…`): bad OCR element/span bboxes (`p1-e16` `[41.28,320.64,555.36,683.28]`, area `186426`; `p1-e14` full-width `12473`, conf `0.245`) produced full-rect white/sampled fills over scanned raster content, wiping borders, neighboring cells, seals, and handwriting. Two previous outputs (`janmadarta-translated.pdf` SHA-256 `e249c23b…`, job `16724b9ff451434b82840a61a841c763`; `janmadarta-translated (1).pdf` SHA-256 `8a9c80f2…`, job `76d2c493d0b841daad5f7cc8e09c9ccc`) both had 248 drawings, 177 white rectangles, 39 large white rectangles, and 488 text characters — visually unchanged despite code changes, because the executed `reconstruction_service.py` lacked the guards.

### Implemented guards in `reconstruct_document`
- `_merge_touching_rects(threshold=1.5)` and tightened `_ocr_redaction_rects`: rejects absurd boxes `>max(base_area*4, 12000)` or wide/thin `>max(base.width*2.5, 240)` and `<max(base.height*2, 24)`.
- Per-OCR-element eligibility gate before any redaction/insertion:
  - `low_confidence`: `conf < 0.30`, or `conf < 0.35` with `area > 3000`, `width > 220`, or `height > 30` (borderline confidence accepted only for small, tight word/line boxes).
  - `oversized_bbox`: `area > 12000` or `width > 260 and height > 24`.
  - `overlaps_signature_region`, `intersects_vector_drawing`, `overlaps_neighbor_text`.
  - Unsafe elements are **preserved**, skipped from redaction and insertion, counted in `elements_skipped`, and recorded in `metadata["ocr_safety_decisions"]` with `[SAFETY_GUARD]` warnings. `job_service._reconstruction_summary` now persists aggregated counts and capped decision lists under `reconstruction.safety_decisions` (`ocr` and `signatures`) in job status/`metadata.json`.
- Raster redaction uses `PDF_REDACT_IMAGE_PIXELS` + `PDF_REDACT_LINE_ART_NONE` (never removes vector line art). Warning: `"[SAFETY_GUARD] Raster (OCR) redaction applied with safety checks; unsafe regions were preserved."`
- `_replace_signatures` refuses candidates overlapping unrelated text/content, records `metadata["signature_safety_decisions"]` (`action`, `reason`), and only replaces high-confidence (`≥0.85`) actual handwritten signature regions with `[signature]` at 5–14 pt; printed labels, blank fields, stamps, logos, handwritten dates/notes remain untouched.

### Focused tests
`backend/tests/test_reconstruction_safety.py` (7 tests): low confidence not redacted/inserted, oversized not redacted, neighbor overlap prevents redaction, safe small OCR reconstructable, signature overlap preserves candidate, safe signature still replaced, job reconstruction summary exposes safety decisions.

### Real-document diagnostic run (guarded code, 2026-12-29)
Source `C:\Users\nigam\Downloads\janmadarta.pdf` (SHA-256 `adc9f752…`, 1 page, 0 drawings, 0 selectable text), job `ac6549d26bde4be891e3dae5a7744a49`, `ne_to_en`, output SHA-256 `2fd65f07…`, diagnostics at `C:\Users\nigam\AppData\Local\Temp\opencode\janmadarta_guard_check\diagnostics.json`.

| Metric (page 1) | Previous output `8a9c80f2…` | Guarded output `2fd65f07…` |
|---|---:|---:|
| Drawings / filled rectangles | 248 / 248 | 124 / 124 |
| Large filled rectangles (>2000 pt²) | 5 | **0** |
| PDF text-layer characters | 488 | 403 |
| `compare_pdfs.py` overall mean absolute diff | 0.051172 | **0.036145** |
| `compare_pdfs.py` non-text mean absolute diff | 0.003337 | **0.002613** |
| Elements inserted / skipped | — | 10 / 41 |
| `[SAFETY_GUARD]` warnings | old vector-drawing warning | 21 preserved OCR regions + 1 preserved signature candidate + redaction-applied notice |
| Signatures replaced | 1 (`[signature]` inserted) | **0** (`p1-signature-0` preserved: overlaps unrelated text/content) |

Validation remained **`critical`** (39 critical, 52 warning, 8 informational issues; 15 missing translated texts, numeric mismatch, 1 overlap) because the OCR source text and translations are still unreliable.

### Verification status (important)
Guards demonstrably reduced destructive fills and pixel difference, but **the birth certificate is NOT fixed**: no human-reviewed approved translation package exists, OCR source text is garbled, validation remains critical, and page-by-page human visual inspection of original vs previous vs new output is still required. This model also cannot ingest PNG images, so visual comparison so far is quantitative (`compare_pdfs.py`) plus rendered PNGs saved for a human reviewer in `C:\Users\nigam\AppData\Local\Temp\opencode\janmadarta_guard_check\`.

---

## 10. Frontend

| File | Responsibility |
|---|---|
| `app/layout.js` | Root layout, metadata `"Kachuwa \| Nepali ↔ English PDF Translation"`, Tailwind CSS |
| `app/globals.css` | Tailwind v4 theme variables (`--accent: #4f46e5`, light theme), system sans |
| `app/page.js` | Main client orchestrator: file/direction state, model status on mount, **Translate / Analyze Layout / Extract Text Only** buttons, real polling (500 ms initial, 1200 ms normal, 2500 ms on error, 5-error retry UI), 404/410 expired-job handling, reverse-direction retry |
| `components/Header.js` | Title/subtitle + "Local processing" badge |
| `components/UploadPanel.js` | Drag-and-drop PDF picker, local type/≤25 MB/non-empty validation, remove button |
| `components/AnalysisPanel.js` | Analysis summary (page counts by type, OCR confidence, coordinates), warnings, per-page cards, expandable element list with bbox/font/confidence |
| `components/ResultsPanel.js` | Routes `analysis`→`AnalysisPanel`, `job`→`JobResultsPanel`; legacy extract/text views, TXT copy/download, warnings, text blocks |
| `components/JobResultsPanel.js` (1,162 lines) | Status pills (direction, job/translation/review/validation status, provider·model), **Download Translated PDF** gated by `download_available`, layout JSON, live progress bar, stats grid, OCR/reconstruction metrics, critical validation issues, uncertain-signature and ambiguous-language notes, categorized warnings, **human review UI** (filters, machine/Gemini suggestions, editable textarea, Accept/Save correction → rebuild, optional overall review), PNG page preview (Original/Translated toggle, prev/next), text view toggles and page-by-page cards |
| `lib/api.js` | Fetch client; `ApiError(message,status,details)`, `parseResponse`, `credentials: "include"` on review/download |

### API client exports (used vs unused)
Used: `extractPdf`, `analyzePdf`, `createTranslationJob`, `getTranslationJob`, `markTranslationReviewed`, `acceptTranslationReviewItem`, `correctTranslationReviewItem`, `jobPreviewUrl`, `jobDownloadUrl`, `downloadTranslatedPdf`, `jobLayoutUrl`, `getTranslationStatus`.
Unused in UI: `translatePdf` (legacy), `getJobLayout`, `getApiUrl`. No wrappers for `/api/health`, `/api/translation/warmup`, `/api/translation/verification/status`, `/v1/models`, or the Phase 1 package endpoints.

### Frontend/back-end documentation drift
- README states human review is required before download (HTTP 409), while `JobResultsPanel.js` describes review as "optional" and `job_service.py` sets `download_available` independent of `mark_translation_reviewed`. Review acceptance and correction endpoints are fully wired.
- `ResultsPanel.js` contains stale text saying OCR will be supported in a future version (OCR is implemented).

---

## 11. Configuration reference (`KACHUWA_*`)

All settings live in `backend/app/config.py` (`Settings` dataclass, `@lru_cache get_settings()`); `config.py` deliberately avoids importing torch/transformers so API/tests start with only `requirements.txt`. Invalid numeric values fall back to defaults.

| Variable | Default | Notes |
|---|---|---|
| `MAX_PDF_BYTES` | `26214400` (25 MB) | min 1 |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | comma-separated |
| `TRANSLATION_PROVIDER` | `nllb` | `nllb`, `hplt`, `indictrans2`; no silent substitution |
| `TRANSLATION_MODEL` | `facebook/nllb-200-distilled-600M` | ~2.46 GB download |
| `TRANSLATION_DEVICE` / `DTYPE` / `QUANTIZE` | `cpu` / `float32` / `none` | quantize lowercased |
| `MODEL_CACHE_DIR` | HF default / `HF_HOME` | optional |
| `MAX_INPUT_TOKENS` / `MAX_NEW_TOKENS` | `384` / `768` | min 32 each |
| `NUM_BEAMS` / `NO_REPEAT_NGRAM_SIZE` | `2` / `3` | min 1 / min 0 |
| `TORCH_THREADS` | `max(1, min(4, logical_cpus//2))` | `.env.example` sets `2` |
| `TRANSLATION_LOCAL_FILES_ONLY` | `0` | set `1` only after cache is complete |
| `WARMUP_ON_STARTUP` | `0` | background daemon warmup thread |
| `TESSERACT_CMD` | auto-detected | Windows default path if present, else `tesseract` |
| `OCR_LANG` / `OCR_DPI` / `OCR_PSM` | `nep+eng` / `300` / `3` | DPI min 150, PSM min 0 |
| `OCR_MIN_CONFIDENCE` | `40.0` | Tesseract 0–100 scale |
| `OCR_PREPROCESS` / `OCR_PREPROCESS_LOW_DPI` | `1` / `150` | enhance low-res/low-contrast only |
| `OCR_DETECT_ORIENTATION` / `OCR_ORIENTATION_MIN_CONFIDENCE` | `1` / `10.0` | only 0/90/180/270 accepted |
| `SIGNATURE_AUTO_REPLACE_MIN_CONFIDENCE` | `0.85` | clamped 0.5–1.0 |
| `MIN_DIGITAL_TEXT_CHARS` | `20` | below this digital page needs OCR |
| `TRANSLATION_BATCH_SIZE` | `1` | min 1 |
| `RECONSTRUCTION_MIN_FONT_SCALE` | `0.55` | clamped 0.2–1.0 |
| `RECONSTRUCTION_MIN_FONT_SIZE` | `6.0` | min 4.0 |
| `NEPALI_FONT` / `NEPALI_BOLD_FONT` / `LATIN_FONT` | auto-detected / auto / None | Nirmala.ttf, NirmalaB.ttf, Noto Devanagari, etc. |
| `OUTPUT_DIR` | `backend/storage/jobs` | — |
| `JOB_TTL_SECONDS` / `JOB_TIMEOUT_SECONDS` | `7200` / `3600` | min 60 each |
| `MAX_CONCURRENT_JOBS` | `1` | `BoundedSemaphore` |
| `VERIFICATION_ENABLED` | `0` | optional Gemini |
| `VERIFICATION_PROVIDER` / `VERIFICATION_MODEL` | `gemini` / `gemini-3.8-flash` | exact model ID |
| `VERIFICATION_API_KEY` | unset | backend-only secret |
| `VERIFICATION_BATCH_SIZE` | `4` | min 1, max 8 |
| `VERIFICATION_TIMEOUT_SECONDS` | `45` | min 5 |
| `VERIFICATION_MIN_CONFIDENCE` | `0.85` | clamped 0–1 |
| `VERIFICATION_MAX_NEW_TOKENS` | `768` | min 32, max 2048 |
| `VERIFICATION_UNLOAD_PRIMARY` | `True` | unload NLLB during Gemini calls |
| Frontend: `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | only frontend env var |

Test-only env vars: `KACHUWA_RUN_REAL_MODEL_TESTS=1`, `HF_HUB_OFFLINE`.

---

## 12. Tests and developer tools

### Test suite (`backend/pytest.ini`: `testpaths = tests`, `addopts = -q`, marker `integration`)
Run from `backend`: `.\venv\Scripts\python.exe -m pytest -q -rs` (or root `.venv` Python).
Current verified result: **193 collected → 192 passed, 1 skipped** (skip: `test_real_translation.py` requires `KACHUWA_RUN_REAL_MODEL_TESTS=1`).

| Module | Items | Coverage |
|---|---:|---|
| `test_benchmark_tool.py` | 12 | Reference validation, dry-run, reviewed-corpus provenance/traceability |
| `test_compare_pdfs.py` | 2 | Identical PDFs diff=0; non-text change detected outside layout-masked text |
| `test_language_and_signature.py` | 11 | Conservative Nepali classification, protected numbers, ambiguous names/Hindi, signature label+ink |
| `test_layout_pipeline.py` | 18 | Table cells, mixed pages, OCR errors, rotation, overflow/shrink/expansion, image avoidance, legacy decoding |
| `test_layout_regression.py` | 6 | Categories A–F: simple text, complex tables, 4-page geometry, scanned mocked OCR, mixed contacts/visuals, rotated watermark |
| `test_pdf_api.py` | 14 | Health/model status, text/PDF extract/translate, invalid/encrypted/oversized PDF, direction, mixed script |
| `test_pipeline_api.py` | 33 | Jobs, verification persistence, review/correction/rebuild, validation gates, scanned/digital/multipage, signatures, ambiguity, 404/409 |
| `test_real_translation.py` | 1 | Real NLLB smoke test both directions (skip-gated) |
| `test_reconstruction_safety.py` | 7 | Phase 2A OCR/signature guard unit cases + safety-decision summary |
| `test_terminology_service.py` | 34 | Bilingual catalogue, context inference, protected values, hallucination safeguards |
| `test_translation_models.py` | 4 | Default NLLB, unknown provider reported (no substitution), HPLT/IndicTrans2 availability |
| `test_translation_package_import.py` | 5 | Package fields, checksum mismatch, unknown/duplicate/missing IDs, NLLB-independent import+reconstruct, route registration |
| `test_translation_unit.py` | 19 | Numeric/identifier preservation, chunking/reassembly, direction, target-language passthrough, failures |
| `test_verification_service.py` | 27 | Gemini structured output, confidence gating, quota/network/JSON errors, caching, request shape |

Shared support: `tests/conftest.py` (`make_pdf`, `devanagari_font`, `client`, `test_settings`, sample PDF bytes fixtures), `tests/fixtures/sample_sentences.txt`.

### Developer tools (`backend/tools/`)
Never imported by the API.
- **`benchmark_translation.py`**: `--reference` (required), `--provider` (default `nllb`), `--model`, `--output`, `--run`. Without `--run` performs dry-run validation only. Requires `cases` and boolean `reviewed`; reviewed corpora need `review_metadata` (`reviewer`, `review_date`, `method`), per-case `document_id`/`element_id`/positive `page_number`, no duplicates. Reports token F1 + exact match, optional BLEU/chrF when `sacrebleu` installed, protected-value and terminology checks. Unreviewed reports are labeled `"EXPLORATORY ONLY..."` — never a ranking/accuracy claim. `reference_example.json` is synthetic and `reviewed: false`.
- **`compare_pdfs.py`**: positional `original translated`, optional `--layout`, `--diff-dir`, `--report`, `--dpi` (default 72). Masks translated text bboxes (only success/skipped with valid bbox) to measure non-text visual change; emits per-page `page-NNN-original.png`, `page-NNN-translated.png`, `page-NNN-diff.png` and a JSON report. Explicitly review evidence, **not** a claim of exact visual preservation.

---

## 13. Known limitations and evidence gaps

1. **No reviewed human translation corpus**: `tools/reference_example.json` is `reviewed: false`; no ranking of models or claim of translation accuracy is supported. Benchmarks label unreviewed results `EXPLORATORY ONLY`.
2. **Real scanned birth certificate is not yet verified**: garbled OCR source text and no human-approved translation package; previous outputs caused destructive white fills. Phase 2A guards are implemented and unit-tested, but fresh real-document reconstruction + page-by-page visual inspection remain outstanding.
3. **Raster covering is not inpainting**: sampled background fills can still affect textures/graphics crossing a word region; guards conservatively preserve unsafe regions instead.
4. **Complex layouts need manual review**: forms, handwriting, overlapping layers, stylized PDFs, tables (preserved visually/structurally, not as editable semantic tables), non-horizontal text (left unchanged with warning).
5. **Font fitting trade-offs**: expansion respects margins, neighbors, table rules, and images; shrink is bounded (`0.55` / `6 pt`) and overflow becomes a warning (`[unresolved]`/`[clipping]`) with full text retained in `layout.json`/TXT.
6. **NLLB license**: `facebook/nllb-200-distilled-600M` is CC-BY-NC-4.0 (non-commercial).
7. **Resource model**: whole PDF parsed/reconstructed in memory; no large-document memory benchmark; whole-document peak memory reported as `"not_measured"`.
8. **Artifact retention**: jobs expire after `KACHUWA_JOB_TTL_SECONDS=7200` and `backend/storage/jobs` is **not** in `.gitignore`, so job folders can appear in `git status` — never commit personal documents.
9. **`.gitignore` caveat**: `frontend/.env.local.example` is tracked, but `!.env.local.example` is missing from the negation list, so a fresh `git add .` would ignore it.
10. **Frontend gaps**: no UI for Phase 1 package export/import/reconstruct; unused legacy client helpers; README/UI drift on review gating; no cancel endpoint despite `cancelled` status existing.
11. **Verification is optional and non-blocking**: Gemini verification is off by default and never sends documents automatically; uncertain results are recorded as suggestions.

---

## 14. Recent work state & changelog of this session

- Verified the active workspace is this directory (the earlier `C:\Users\nigam\Downloads\...` copy no longer exists); Phase 1 and Phase 2A code lives here.
- **Fixed 2 Phase 2A regressions without weakening tests**:
  - `reconstruction_service.py`: refined low-confidence OCR gate to `conf < 0.30` or (`conf < 0.35` with `area > 3000` or `width > 220` or `height > 30`) so small tight `0.32`-confidence OCR from `test_layout_regression.py` remains reconstructable while large/garbage regions (e.g. `0.245` conf, `12473` area) stay preserved. `test_reconstruction_safety.py` (`0.2` conf) still passes.
  - `reconstruction_service.py`: restored `"Raster (OCR)"` substring in the `[SAFETY_GUARD]` warning expected by `test_pipeline_api.py::test_job_scanned_page_uses_ocr_and_preserves_image`.
- **Fixed Phase 1 HTTP wiring**: `backend/app/main.py` now calls `app.include_router(translation_package_router)` and lists the three package endpoints in `GET /`; previously the router was imported but never registered (all three endpoints returned 404).
- Persisted structured `[SAFETY_GUARD]` decisions in `reconstruction.safety_decisions` (job status/`metadata.json`) and added a focused test for the summary aggregation.
- Added `test_translation_package_routes_are_registered` to prevent Phase 1 route wiring regressions.
- Verified `pytest -q -rs` from `backend` → **192 passed, 1 skipped**; focused safety/package/previously failing tests → **12 passed**.
- Ran fresh `janmadarta.pdf` job `ac6549d26bde4be891e3dae5a7744a49` with verified guards; recorded full diagnostics and quantitative diffs (see §9). Destructive large fills dropped from 5 to 0, non-text MAD dropped ~22%, signature candidate preserved; validation still critical.
- **Still outstanding**: human-reviewed approved translation package for `janmadarta.pdf`, page-by-page human visual inspection of rendered original/previous/new PNGs, and optional frontend UI for Phase 1 package export/import.

---

## 15. Quick index

| Need | Look at |
|---|---|
| User workflow / setup / troubleshooting | `README.md`, `backend/README_TRANSLATION.md` |
| Add or change an API endpoint | `backend/app/routes/*.py`, `backend/app/main.py` |
| Change env knobs | `backend/app/config.py`, `backend/.env.example` |
| Change layout extraction / OCR / signature detection | `layout_service.py`, `ocr_service.py`, `signature_service.py`, `language_service.py` |
| Change translation behavior / model | `translation_service.py`, `terminology_service.py`, `translation_models.py`, `verification_service.py` |
| Change PDF rebuild / safety guards | `reconstruction_service.py` |
| Change job lifecycle / validation gates / review | `job_service.py` |
| External translation export/import | `translation_package_schema.py`, `translation_package_service.py`, `translation_import_service.py`, `translation_package_routes.py` |
| Modify UI | `frontend/app/page.js`, `frontend/components/*.js`, `frontend/lib/api.js` |
| Evaluate translation quality or visual diffs | `backend/tools/benchmark_translation.py`, `backend/tools/compare_pdfs.py` |
