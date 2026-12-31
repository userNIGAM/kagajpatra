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
| `POST` | `/api/pdf/jobs/{id}/review` | Confirm review and rebuild/revalidate the PDF |
| `POST` | `/api/pdf/jobs/{id}/review/items/{element_id}/accept` | Accept one machine translation |
| `PUT` | `/api/pdf/jobs/{id}/review/items/{element_id}` | Save a correction and rebuild/revalidate |
| `GET` | `/api/pdf/jobs/{id}/download` | Download reconstructed PDF |
| `GET` | `/api/pdf/jobs/{id}/layout` | Download layout JSON |

`POST /api/pdf/jobs` accepts multipart fields `file` and `direction`
(`ne_to_en` or `en_to_ne`). The job runs analysis → translation →
reconstruction. When translation fails, the job status is `failed`; the layout
and original extracted text remain available.

Review items retain their source text, stable element IDs, and original
bounding boxes. Review status (`pending`, `accepted`, or `corrected`) is
separate from PDF layout validation. A correction updates the matching layout
element and triggers reconstruction; download remains blocked while any
critical validation error remains.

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
  Tesseract OCR at the configured DPI with `nep+eng`. Low-resolution pages can
  receive a conditional grayscale/contrast pass, kept only when OCR word
  coverage remains comparable. Orientation correction is confidence-gated.
  Word confidence and pixel/PDF coordinates are retained. Per-page
  classification is `digital`, `scanned`, `mixed`, or `empty`.
- Digital text is normalized into `DocumentLayout` elements with stable IDs,
  bboxes, fonts, spans/lines, and original `content`.
- Element-level translation updates `translated_text`/status without changing
  IDs. Text is split at paragraph and sentence boundaries into chunks bounded by
  `KACHUWA_MAX_INPUT_TOKENS` (default 384). Pure target-language and
  numeric/punctuation-only chunks are preserved without inference.
- Reconstruction keeps the original page as background, redacts only translated
  digital text, covers OCR text with per-word regions and sampled background
  colors, and reinserts translated text. This is not texture-aware inpainting;
  complex backgrounds and graphics crossing text may be affected. Fitting is
  font-size-first: preserve the original
  size and wrap, expand the box horizontally then vertically into free space,
  tighten line spacing, and only then reduce the font. Upward shifts are capped to
  half the element height or 12 pt. Truncation is the explicit last resort.
- Expansion avoids neighbouring text, page margins, vertical/horizontal table
  rules and image rectangles. Warnings carry the page, element ID, original and
  final font size, original and adjusted bbox, reason and overlap status, and are
  classified as `layout-expanded`, `spacing-adjusted`, `minor-shrink`,
  `significant-shrink`, `unresolved` or `overlap`. Missing glyphs, font
  substitution, raster covering and image/vector changes are also reported.
- NLLB generation success is not treated as semantic verification. The results
  panel shows each source/translated element and keeps PDF download disabled
  until the user confirms review. The reconstructed preview remains available
  beforehand; critical final-PDF overlaps or out-of-page text still block
  download regardless of review.
- Optional English-to-Nepali verification sends small sequential batches to the
  configured provider and is disabled by default. The hosted `gemini` provider
  uses the Gemini Developer API. The `local` provider uses a configured Hugging
  Face seq2seq checkpoint and never assumes that checkpoint is suitable for
  Nepali without independent testing.
- Configure `KACHUWA_VERIFICATION_ENABLED=1` and
  `KACHUWA_VERIFICATION_API_KEY` in the backend environment. The API key is sent
  only in the backend request header. Verification results and the initial NLLB
  output are stored separately in `layout.json` and job status; only a
  high-confidence, deterministic-check-passing correction is used for
  reconstruction. Uncertain or legal-language corrections remain suggestions
  for human review. Quota exhaustion, rate limits, invalid model responses, and
  network errors leave the NLLB translation intact and do not fail PDF creation.
- Google AI Studio's free tier and billing are controlled by the Google project,
  not by an API request flag. The application does not configure or enable
  billing, paid service tiers, paid tools, or an alternate model. To ensure no
  charges, use a project with no linked paid billing account and confirm its
  active tier and per-model quota in AI Studio. Google may use free-tier content
  to improve its products; do not send confidential documents unless that is
  acceptable.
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

## Optional Gemini verification

The initial translator remains `facebook/nllb-200-distilled-600M`. To enable
remote semantic verification, copy `backend/.env.example` to `backend/.env`,
create a Gemini API key in Google AI Studio, and set:

```dotenv
KACHUWA_VERIFICATION_ENABLED=1
KACHUWA_VERIFICATION_PROVIDER=gemini
KACHUWA_VERIFICATION_MODEL=gemini-3.8-flash
KACHUWA_VERIFICATION_API_KEY=your-key
```

The model request uses the structured-output `generateContent` endpoint,
bounded batches, a confidence threshold, and an in-process bounded cache. No
retry is made after quota/rate-limit responses, avoiding extra requests; the
NLLB result remains available and PDF processing continues. A model 404 is
reported as unavailable; the service will not fall back to another model. The
API does not offer a parameter that forces free billing: whether a request is
free depends on the Google AI Studio project's tier and billing configuration.
Keep paid billing unlinked if zero spend is required.

The official model documentation currently lists both `gemini-3.8-flash` and
`gemini-3.1-flash-lite` as stable models with structured outputs and free-tier
token pricing. The latter is a candidate alternative, not a quality-certified
replacement for Nepali legal translation. No human-reviewed parallel reference
corpus is included in this repository; live quality comparisons require such a
corpus and an API key.

Verification is direction-aware. English-to-Nepali and Nepali-to-English each
use their own instruction, protected-value checks, target-script checks, and
terminology hints. Nepali-to-English correction is blocked automatically when
the proposal still contains untranslated Devanagari, drops a numeric value, or
touches legal language; those cases remain visible for review. Verification
findings never gate reconstruction or download.

## Nepali language classification

Devanagari script alone does not prove Nepali: the same script is used for
Hindi, Sanskrit, names, and quotations. During Nepali-to-English conversion,
each element is classified using Nepali function words, lexical evidence,
inflectional suffixes, and Hindi counter-evidence. Elements classified as
`ambiguous` are preserved in the original script and reported in job analysis;
they are not sent to the translator without evidence. English and numeric or
currency-only content is protected from translation.

This is intentionally conservative. It can leave a short genuine Nepali form
label untranslated when there is no contextual evidence. The job analysis
reports the count as `ambiguous_language_elements` so the user can review it.

Known administrative field labels (for example `पत्र संख्या`, `मिति`, `नाम`,
`विषय`, `सन्दर्भ`) use a deterministic `label: value` rebuild when the value is
only digits, dates, identifiers, or Latin text. This preserves structured
values and avoids trusting a model output that can hallucinate on a very short
line; a value containing Devanagari prose is still left to the model.

## Signature handling

Signature replacement is opt-in evidence-based behaviour, not a general
content filter:

- PDF signature widgets are accepted automatically.
- A signature/signatory label with adjacent ink is accepted when its confidence
  meets `KACHUWA_SIGNATURE_AUTO_REPLACE_MIN_CONFIDENCE` (default `0.85`).
- Lower-confidence candidates are marked `uncertain` and left completely
  unchanged; the page warning and validation report explain why.
- Printed names, signature labels, stamps, logos, and ordinary handwriting are
  preserved. Only the accepted visible signature region is redacted and
  replaced with the literal `[signature]`.
- Compact ink fully inside the accepted region is removed. If a larger drawing
  (such as a table border) merely passes through the region, only fully covered
  line art is removed and the job warns for manual review instead of deleting
  the border. Intentionally removed signature ink is excluded from the
  missing-drawing comparison.

Layout JSON exposes `signature_regions` per page. Job analysis exposes
`signature_candidates` and `signature_candidates_uncertain`; reconstruction
reports `signatures_replaced`; validation reports expected and found
`[signature]` markers. Deliberately preserved ambiguous Devanagari is reported
as `ambiguous_language_preserved` and is informational, not a critical
translation failure. Spreadsheet-style cells and form labels are never treated
as signatures solely because they contain the word "signature".

## Benchmarking models

`tools/benchmark_translation.py` compares a provider against a JSON reference
file without running during normal conversion:

```powershell
# Validate the file only (no model is loaded).
.\venv\Scripts\python.exe -m tools.benchmark_translation `
  --reference tools/reference_example.json

# Run the configured provider and write a report.
.\venv\Scripts\python.exe -m tools.benchmark_translation `
  --reference path\to\reviewed-reference.json --run --output report.json
```

The bundled `tools/reference_example.json` is a synthetic smoke-test file marked
`"reviewed": false`. The tool labels such reports **EXPLORATORY ONLY** and must
not be used to rank models or claim accuracy. A real ranking requires a
human-reviewed parallel corpus, terminologist sign-off, and visual PDF checks.
The tool reports BLEU/chrF when `sacrebleu` is installed plus protected-value
and terminology adherence checks.

Visual comparison is a separate review step:

```powershell
.\venv\Scripts\python.exe -m tools.compare_pdfs `
  original.pdf translated.pdf --layout layout.json `
  --diff-dir diffs --report visual-report.json
```

Text is masked using the layout's element boxes, so the `non_text_*` difference
measures images, stamps, logos, rules, and geometry outside translated text.
The tool saves original/translated/diff PNGs. It reports measurements only and
does not claim exact visual preservation.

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

`tests/test_real_translation.py` is gated by
`KACHUWA_RUN_REAL_MODEL_TESTS` (accepted values: `1`, `true`, or `yes`) and
has an additional `integration` marker. Without the environment variable,
pytest skips it; a skipped test is not a real-model pass. The command above
must be run from `backend`. The first run may download roughly 2.46 GB from
Hugging Face, needs a working network connection and enough disk space, and
loads the checkpoint into RAM for CPU inference. In the current validation
session, setting the variable explicitly caused the test to run and pass; it
translated its fixed sentence sample in both directions. That is a model
smoke test, not real-document or translation-accuracy evidence.

## Real-document validation protocol

### Current evidence and status

No representative real Nepali PDFs or professionally reviewed
Nepali-to-English references are currently available in the workspace.
Consequently, mark the following **NOT YET VERIFIED**:

- Real-world OCR quality on scanned Nepali documents.
- Translation accuracy, terminology, completeness, names, dates, amounts,
  identifiers, negation, conditions, and unchanged English content in real
  documents.
- Signature/stamp/handwriting discrimination on real documents.
- Visual reconstruction quality on real pages, including clipping, overlaps,
  tables, columns, images, stamps, and text positions.

Existing regression coverage is synthetic. It includes simple formatted text,
table rules and numeric cells, a four-page mixed-geometry PDF, a scanned-image
fixture with mocked OCR, mixed digital/image content, rotated/watermarked
formatting, signature-label-plus-ink detection/replacement, and automated
rendered-PDF difference checks. The real-model integration test uses fixed
sentences only. These tests establish pipeline behavior under their fixtures;
they do not establish reliability on real documents.

The current synthetic coverage maps to the intake categories as follows:

| Scenario | Existing synthetic coverage | Still needs real samples |
| --- | --- | --- |
| Digital Nepali PDF | Selectable Nepali text is analyzed and reconstructed. | Embedded-font/legacy encodings and naturally laid-out Nepali text. |
| Scanned Nepali PDF | A rasterized Nepali fixture exercises OCR when Nepali Tesseract data is installed. | Real scan quality, skew, blur, handwriting, stamps, and OCR accuracy. |
| Mixed Nepali-English PDF | Mixed-script and mixed digital/image fixtures exercise classification and preservation. | Real multilingual forms, unusual ordering, and accurate element-by-element translation. |
| Government/administrative document | Synthetic labels and a signature-label fixture exercise relevant paths. | Authentic letters, forms, seals, names, and administrative conventions. |
| Financial document | Synthetic figures exercise numeric preservation and mismatch checks. | Real statements, receipts, budgets, currencies, and financial terminology. |
| Tables/forms/stamps/signatures | Synthetic table rules, logo/image, and one drawn signature are tested. | Stamps alongside signatures, handwritten notes/dates, multiple signatures, digital signature appearances, and real form lines. |
| Multipage PDF | A synthetic four-page, mixed-geometry document is tested. | Real multipage files with repeated headers/footers and varied content per page. |

### Intake and per-document run

Use public, redacted, or explicitly authorized documents. Keep sensitive source
PDFs and outputs outside version control. Assign a stable document ID and
record the document category (government letter, administrative form,
registration, financial, or other), page count, whether each page is digital,
scanned, or mixed, and the presence of tables, signatures, stamps, handwriting,
and existing English text.

For each document:

1. Keep the untouched input and record its SHA-256, page count, page dimensions,
   rotation, and file name. Do not use a synthetic PDF as a substitute for this
   real-document run.
2. Start the backend and submit the file through the app or
   `POST /api/pdf/jobs` as multipart `file` plus `direction=ne_to_en`. Poll
   `GET /api/pdf/jobs/{job_id}` until it reaches `completed` or `failed`, then
   save the original, output PDF, layout JSON, job metadata, and logs under the
   same document ID. This is the normal per-document job with the configured
   NLLB provider. Record the configured model ID, cached model revision if
   available, device, start/end time, peak process memory, and whether optional
   verification was enabled and actually available. Do not send confidential
   documents to a remote verification provider. The job status response and
   persisted `metadata.json` include a versioned `report` object; retrieve
   the latest full report with:

   ```powershell
   $job = Invoke-RestMethod "http://127.0.0.1:8000/api/pdf/jobs/$jobId"
   $job.report | ConvertTo-Json -Depth 10 |
     Set-Content -Encoding utf8 path\to\document-report.json
   ```

3. Count translated, preserved/skipped, ambiguous/uncertain, and failed text
   elements from the job/layout result. Inspect the source and output text
   element by element. Record omissions, additions, incomplete sentences,
   terminology errors, grammar errors, and preservation errors. Check names,
   dates, amounts, identifiers, negation, conditions, and every pre-existing
   English element explicitly.
4. For a human accuracy sample, have a qualified Nepali-English reviewer
   produce or approve the English reference directly from the Nepali source.
   Record reviewer role, review date, document ID, and element IDs. Never mark
   machine-generated or unreviewed text as human-reviewed. Do not calculate
   model rankings without professionally reviewed references.
5. Test signature cases individually when present: handwritten signatures,
   digital signature appearances, multiple signatures on a page, signatures
   next to printed names, official stamps, handwritten dates, and handwritten
   notes. Verify that only the signature ink is replaced with `[signature]`;
   stamps, names, notes, logos, and form lines remain.
6. Compare page count, page dimensions, rotation, tables/columns, and
   source/output text positions. Check for clipping and overlap, and render
   and visually inspect every output page, including images and stamps. Save
   the comparison report and all rendered diff images. Example:

   ```powershell
   .\venv\Scripts\python.exe -m tools.compare_pdfs `
     path\to\original.pdf path\to\translated.pdf `
     --layout path\to\layout.json `
     --diff-dir path\to\diffs --report path\to\visual-report.json --dpi 150
   ```

   The comparison tool measures page counts, page geometry, and pixel
   differences (including differences outside translated text boxes when
   layout is supplied). Its measurements do not replace inspection of every
   rendered page or element-position checks.

Keep a separate result row per document. A useful record is:

| Field | Record |
| --- | --- |
| Document ID / category / source type | Stable ID; letter/form/registration/financial; digital/scanned/mixed |
| Input facts | SHA-256, page count, page sizes, rotations, tables and visual features |
| Structured job report | Filename, page count, extracted/Nepali/English/ambiguous/OCR element counts, translated/preserved/failed/skipped counts |
| Model execution | Provider, model ID/revision, device, duration, peak memory if measured, verification availability |
| Validation/output | Warnings, critical errors, output generated/downloadable, output size |
| Human translation review | Reviewer and date, reviewed element IDs, completeness and accuracy findings |
| Signature review | Cases present; signatures replaced; stamps/notes/names/lines preserved |
| Reconstruction | Output page facts, clipping/overlap/position findings, visual-diff metrics and inspected pages |
| Result classification | Automated result, actual inference result, human-reviewed accuracy, visual inspection, limitations |

`report.peak_memory_bytes` is currently `null` and
`report.peak_memory_status` is `not_measured`: per-job peak RSS sampling is not
implemented. Do not substitute the separate model smoke-test memory reading
for a document-job measurement. Other report counters are derived from the
job's extracted layout, translation outcomes, signature metadata, and PDF
validation issues. The report lists validation warnings and critical errors
separately. A generated PDF can remain downloadable when validation finds
critical issues; the report must be reviewed before using that output.
For job-level counts, a text element is counted as translated only when its
final text differs from its source; unchanged target-language content is
counted as preserved/skipped instead.

### Preparing human-reviewed model comparisons

The existing `tools/benchmark_translation.py` accepts a JSON reference corpus;
the bundled `tools/reference_example.json` is synthetic and has
`"reviewed": false`. Keep that value false for exploratory data. Only set
`"reviewed": true` after a qualified human has reviewed every reference against
its Nepali source. A reviewed corpus must also include `review_metadata` with
non-empty `reviewer`, `review_date`, and `method` fields. Each reviewed case
must have a non-empty `reference`, `document_id`, `element_id`, and positive
integer `page_number`, alongside its Nepali `source`. The benchmark validates
these fields and carries corpus/reviewer metadata into the report; it cannot
independently certify the reviewer's qualifications or that the reference was
actually human-produced.

Build the corpus from source PDFs element by element. Preserve document, page,
and layout-element IDs so each pair can be traced back to the original. Have a
qualified Nepali-English reviewer author or approve each English reference
directly from the Nepali source, and review names, dates, amounts, identifiers,
negation, and conditions. Use the same source pairs, direction, references,
protected values, and terminology for every candidate. Store the reviewed
corpus securely and retain its provenance; do not put confidential documents
in source control. Include a stable `corpus_id` and `version`; each case should
have a stable `id` plus `document_id`, `page_number`, and `element_id`. Record
the source PDF SHA-256 in a secure document manifest keyed by `document_id`.
The benchmark rejects empty reviewed corpora and duplicate
document/page/element references. No reviewed corpus is available yet, so the
existing sample must stay `"reviewed": false`.

Run each compatible candidate independently and keep the JSON reports:

```powershell
# Run from backend; use the same reviewed reference file for every candidate.
.\venv\Scripts\python.exe -m tools.benchmark_translation `
  --reference path\to\reviewed-reference.json --provider nllb `
  --model facebook/nllb-200-distilled-600M --run --output path\to\nllb.json
.\venv\Scripts\python.exe -m tools.benchmark_translation `
  --reference path\to\reviewed-reference.json --provider hplt `
  --model path\to\converted-hplt-checkpoint --run --output path\to\hplt.json
.\venv\Scripts\python.exe -m tools.benchmark_translation `
  --reference path\to\reviewed-reference.json --provider indictrans2 `
  --model path\to\compatible-indictrans2-checkpoint --run --output path\to\indictrans2.json
```

NLLB requires the configured Hugging Face model and translation dependencies.
HPLT requires a Nepali-English checkpoint converted to a Transformers-compatible
format; official Marian `.npz` files cannot be loaded directly by this adapter.
IndicTrans2 additionally requires `IndicTransToolkit` and a compatible
checkpoint/direction. Keep NLLB as the baseline. Do not install or load HPLT or
IndicTrans2 until compatibility, memory requirements, license, and direction
support have been checked. Run only one model at a time; each benchmark run
unloads its model before returning. Checkpoint or dependency availability is
not evidence of translation quality. Do not rank candidates from the synthetic
example, unreviewed references, or different source sets. Report per-document
findings separately from corpus metrics.

## Replacing the model

Set `KACHUWA_TRANSLATION_PROVIDER` to choose an engine. Built-in options:

| Provider | Directions | Requirements and status |
| --- | --- | --- |
| `nllb` (default) | `ne_to_en`, `en_to_ne` | `torch` + `transformers`; free and offline after download. |
| `hplt` | Usually one pair | A Hugging Face-converted checkpoint. The official HPLT v2.0 Nepali-English repositories are Marian `.npz` files and are reported unavailable rather than loaded incorrectly. |
| `indictrans2` | Usually Indic→English | `torch`, `transformers`, and `IndicTransToolkit`. |

Providers are never substituted silently. An unknown provider returns a clear
configuration error at request time, and a direction the selected checkpoint
cannot translate is reported instead of being routed to another model. Model
loading remains lazy and sequential so only one large checkpoint is resident.

For NLLB, set `KACHUWA_TRANSLATION_MODEL` to another compatible checkpoint. The
tokenizer must expose both `npi_Deva` and `eng_Latn`; the engine refuses to
silently substitute a different language. Larger checkpoints need more RAM and
CPU time. To add a new family, implement the `TranslationEngine` protocol in
`app/services/translation_service.py` and register it in
`app/services/translation_models.py`.
