"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  FileDown,
  FileJson,
  FileText,
  Image as ImageIcon,
  Languages,
  Loader2,
  ScanLine,
} from "lucide-react";
import { downloadTranslatedPdf, jobLayoutUrl, jobPreviewUrl } from "@/lib/api";

const ACTIVE_STATUSES = new Set(["queued", "analyzing", "translating", "reconstructing"]);

function safeBase(filename) {
  return (filename || "document").replace(/\.pdf$/i, "") || "document";
}

function downloadText(filename, text, suffix) {
  const blob = new Blob([text || ""], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeBase(filename)}-${suffix}.txt`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

async function copyText(text, setCopied) {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  setCopied(true);
  setTimeout(() => setCopied(false), 1600);
}

function dirLabel(direction) {
  return direction === "en_to_ne" ? "English → Nepali" : "Nepali → English";
}

function statusTone(status) {
  const tones = {
    completed: "bg-emerald-100 text-emerald-700",
    failed: "bg-red-100 text-red-700",
    cancelled: "bg-slate-200 text-slate-700",
    queued: "bg-slate-100 text-slate-700",
    analyzing: "bg-indigo-100 text-indigo-700",
    translating: "bg-indigo-100 text-indigo-700",
    reconstructing: "bg-indigo-100 text-indigo-700",
  };
  return tones[status] || "bg-slate-100 text-slate-700";
}

function statusLabel(status) {
  const labels = {
    queued: "Queued",
    analyzing: "Analysing layout",
    translating: "Translating",
    reconstructing: "Reconstructing PDF",
    completed: "Completed",
    failed: "Failed",
    cancelled: "Cancelled",
  };
  return labels[status] || status;
}

function pageTypeLabel(value) {
  const labels = {
    digital: "Digital",
    scanned: "Scanned / OCR",
    mixed: "Mixed",
    empty: "Empty",
  };
  return labels[value] || value;
}

function pageTypeTone(value) {
  if (value === "digital") return "bg-emerald-100 text-emerald-700";
  if (value === "scanned") return "bg-amber-100 text-amber-700";
  if (value === "mixed") return "bg-indigo-100 text-indigo-700";
  return "bg-slate-100 text-slate-600";
}

function formatSeconds(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  if (value < 1) return "<1s";
  if (value < 60) return `${value.toFixed(1)}s`;
  return `${Math.floor(value / 60)}m ${Math.round(value % 60)}s`;
}

function formatBytes(bytes) {
  if (typeof bytes !== "number") return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatConfidence(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return null;
  return `${(value * 100).toFixed(1)}%`;
}

export default function JobResultsPanel({ job }) {
  const [view, setView] = useState("both");
  const [copiedOriginal, setCopiedOriginal] = useState(false);
  const [copiedTranslated, setCopiedTranslated] = useState(false);
  const [previewPage, setPreviewPage] = useState(1);
  const [previewSource, setPreviewSource] = useState(job.download_available ? "translated" : "original");
  const [previewError, setPreviewError] = useState("");
  const [showAllPages, setShowAllPages] = useState(false);
  const [downloadStatus, setDownloadStatus] = useState("idle");
  const [downloadError, setDownloadError] = useState("");

  useEffect(() => {
    setPreviewPage(1);
    setPreviewSource(job.download_available ? "translated" : "original");
    setPreviewError("");
    setShowAllPages(false);
    setDownloadStatus("idle");
    setDownloadError("");
  }, [job.job_id, job.download_available]);

  const pages = job.pages || [];
  const analysis = job.analysis || {};
  const translation = job.translation || {};
  const reconstruction = job.reconstruction || {};
  const validation = reconstruction.validation || {};
  const isActive = ACTIVE_STATUSES.has(job.status);
  const hasOriginal = !!job.original_text?.trim();
  const hasTranslated = !!job.translated_text?.trim();
  const canPreview = job.preview_available && (job.total_pages || analysis.total_pages || pages.length);
  const totalPages = job.total_pages || analysis.total_pages || pages.length || 1;

  useEffect(() => {
    if (previewPage > totalPages) setPreviewPage(1);
  }, [previewPage, totalPages]);
  const previewUrl = jobPreviewUrl(job.job_id, previewPage, previewSource);
  const pagesToShow = showAllPages ? pages : pages.slice(0, 20);
  const warnings = job.warnings || [];
  const isDownloading = downloadStatus === "downloading";

  async function handleTranslatedDownload() {
    if (!job.download_available || isDownloading) return;
    setDownloadStatus("downloading");
    setDownloadError("");
    try {
      const { blob, filename } = await downloadTranslatedPdf(job.job_id);
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = filename || `${safeBase(job.filename)}-translated.pdf`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
      setDownloadStatus("success");
    } catch (error) {
      setDownloadStatus("error");
      setDownloadError(
        error?.message ||
          "The translated PDF could not be downloaded. Please try again."
      );
    }
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <h2 className="text-lg font-semibold text-slate-900">Layout-preserving translation</h2>
            <p className="break-all text-sm text-slate-500">{job.filename}</p>
            <div className="mt-2 flex flex-wrap gap-2 text-xs">
              <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-1 font-medium text-indigo-700">
                <Languages size={13} /> {dirLabel(job.direction)}
              </span>
              <span className={`rounded-full px-2.5 py-1 font-medium ${statusTone(job.status)}`}>
                {statusLabel(job.status)}
              </span>
              {translation.provider && (
                <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                  {translation.provider} · {translation.model}
                </span>
              )}
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            {job.download_available && (
              <button
                type="button"
                onClick={handleTranslatedDownload}
                disabled={isDownloading}
                aria-busy={isDownloading}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:cursor-wait disabled:opacity-70"
              >
                {isDownloading ? (
                  <Loader2 size={16} className="animate-spin" />
                ) : (
                  <FileDown size={16} />
                )}
                {isDownloading ? "Preparing PDF…" : "Download Translated PDF"}
              </button>
            )}
            {job.layout_available && (
              <a
                href={jobLayoutUrl(job.job_id)}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
              >
                <FileJson size={16} /> Layout JSON
              </a>
            )}
          </div>
        </div>

        {downloadStatus === "success" && (
          <p className="mt-3 flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-sm text-emerald-800">
            <CheckCircle2 size={16} /> Translated PDF downloaded.
          </p>
        )}
        {downloadStatus === "error" && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
            <AlertTriangle size={16} className="mt-0.5 shrink-0" />
            <span className="break-words">{downloadError}</span>
          </div>
        )}

        <div className="mt-5">
          <div className="flex items-center justify-between gap-3 text-sm">
            <span className="flex items-center gap-2 font-medium text-slate-700">
              {isActive && <Loader2 size={15} className="animate-spin text-indigo-600" />}
              {job.message || statusLabel(job.status)}
            </span>
            <span className="shrink-0 font-mono text-xs text-slate-500">{job.progress.toFixed(0)}%</span>
          </div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100">
            <div
              className={`h-full rounded-full transition-all duration-500 ${job.status === "failed" ? "bg-red-500" : "bg-indigo-600"}`}
              style={{ width: `${Math.max(0, Math.min(100, job.progress))}%` }}
            />
          </div>
          <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs text-slate-500">
            <span>{job.pages_processed}/{job.total_pages || analysis.total_pages || 0} pages processed</span>
            <span>Elapsed {formatSeconds(job.elapsed_seconds)}</span>
          </div>
        </div>

        {job.error && (
          <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
            <p className="font-medium">Processing failed</p>
            <p className="mt-1 break-words">{job.error}</p>
            {hasOriginal && (
              <p className="mt-2 text-xs">The extracted original text is preserved below and can still be downloaded.</p>
            )}
          </div>
        )}

        <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <Stat label="Pages" value={job.total_pages || analysis.total_pages || 0} />
          <Stat
            label="Translated elements"
            value={`${translation.translated ?? 0}/${translation.total ?? analysis.text_elements ?? 0}`}
            tone={translation.translated ? "green" : "slate"}
          />
          <Stat
            label="OCR pages"
            value={analysis.ocr_pages ?? 0}
            tone={analysis.ocr_pages ? "amber" : "slate"}
          />
          <Stat
            label="Visuals preserved"
            value={
              reconstruction.images_before !== undefined
                ? `${reconstruction.images_after}/${reconstruction.images_before} images`
                : "—"
            }
            detail={
              reconstruction.drawings_before !== undefined
                ? `${reconstruction.drawings_after}/${reconstruction.drawings_before} vector`
                : ""
            }
          />
          <Stat
            label="PDF layout check"
            value={
                validation.status === "passed"
                  ? "Passed"
                  : validation.status === "warning"
                    ? "Warnings"
                    : validation.status === "critical"
                      ? "Critical"
                      : "Pending"
            }
            tone={
                validation.status === "passed"
                  ? "green"
                  : validation.status === "critical"
                    ? "red"
                    : validation.status === "warning"
                      ? "amber"
                      : "slate"
            }
            detail={`${validation.issue_counts?.critical ?? 0} critical · ${validation.issue_counts?.warning ?? 0} warnings`}
          />
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <MiniStat label="Inserted" value={reconstruction.elements_inserted ?? 0} />
          <MiniStat label="Skipped" value={reconstruction.elements_skipped ?? 0} />
          <MiniStat label="Output size" value={formatBytes(reconstruction.output_size)} />
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          <MiniStat
            label="Bounding boxes measured"
            value={`${validation.bbox_elements_measured ?? 0}/${validation.translated_text_elements_expected ?? 0}`}
          />
          <MiniStat
            label="Mean position shift"
            value={
              validation.mean_bbox_anchor_shift_pt == null
                ? "—"
                : `${validation.mean_bbox_anchor_shift_pt} pt`
            }
          />
          <MiniStat
            label="Text elements missing"
            value={validation.translated_text_elements_missing ?? 0}
          />
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-3 lg:grid-cols-7">
          <MiniStat label="Boxes expanded" value={reconstruction.elements_expanded ?? 0} />
          <MiniStat label="Font adjusted" value={reconstruction.elements_font_reduced ?? 0} />
          <MiniStat label="Spacing adjusted" value={reconstruction.elements_spacing_adjusted ?? 0} />
          <MiniStat label="Shifted" value={reconstruction.elements_shifted ?? 0} />
          <MiniStat label="Truncated" value={reconstruction.elements_truncated ?? 0} />
          <MiniStat label="Overlaps" value={reconstruction.overlaps ?? 0} />
          <MiniStat label="Possible clipping" value={validation.text_overflow_elements ?? 0} />
        </div>

        {warnings.length > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            <p className="flex items-center gap-2 font-medium"><AlertTriangle size={16} /> Layout / translation warnings</p>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {warnings.slice(0, 12).map((warning, index) => (
                <li key={index} className="break-words">{warning}</li>
              ))}
            </ul>
            {warnings.length > 12 && (
              <p className="mt-2 text-xs">{warnings.length - 12} additional warning(s). Export the layout JSON for the full record.</p>
            )}
          </div>
        )}
      </div>

      {canPreview && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                <ImageIcon size={18} className="text-indigo-600" /> Page preview
              </h3>
              <p className="mt-1 text-sm text-slate-500">
                {previewSource === "translated"
                  ? "Preview of the reconstructed PDF, rendered by the backend."
                  : "Preview of the original upload, rendered by the backend."}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
                <button
                  type="button"
                  onClick={() => { setPreviewSource("original"); setPreviewError(""); }}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium ${previewSource === "original" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"}`}
                >
                  Original
                </button>
                <button
                  type="button"
                  onClick={() => { setPreviewSource("translated"); setPreviewError(""); }}
                  disabled={!job.download_available}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-50 ${previewSource === "translated" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600"}`}
                >
                  Translated
                </button>
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => { setPreviewPage((value) => Math.max(1, value - 1)); setPreviewError(""); }}
                  disabled={previewPage <= 1}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                >
                  Previous
                </button>
                <span className="px-2 text-xs text-slate-500">{previewPage} / {totalPages}</span>
                <button
                  type="button"
                  onClick={() => { setPreviewPage((value) => Math.min(totalPages, value + 1)); setPreviewError(""); }}
                  disabled={previewPage >= totalPages}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
          <div className="mt-4 flex min-h-[320px] items-center justify-center rounded-xl border border-slate-200 bg-slate-100 p-4">
            {previewError ? (
              <p className="max-w-md text-center text-sm text-red-700">{previewError}</p>
            ) : (
              <img
                src={previewUrl}
                alt={`Page ${previewPage} preview`}
                className="max-h-[720px] w-auto max-w-full rounded-lg border border-slate-200 bg-white shadow-sm"
                onError={() => setPreviewError("The preview could not be rendered. The PDF and layout JSON may still be available.")}
              />
            )}
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-2">
            {["both", "stacked", "original", "translated"].map((value) => (
              <button
                key={value}
                type="button"
                onClick={() => setView(value)}
                className={`rounded-lg px-3 py-2 text-sm font-medium ${view === value ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
              >
                {value === "both" ? "Side by side" : value === "stacked" ? "Stacked" : value === "original" ? "Original" : "Translated"}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => copyText(job.original_text, setCopiedOriginal)} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">
              {copiedOriginal ? <CheckCircle2 size={16} className="text-emerald-600" /> : <Copy size={16} />}
              {copiedOriginal ? "Copied" : "Copy original"}
            </button>
            <button type="button" onClick={() => downloadText(job.filename, job.original_text, "original")} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">
              <Download size={16} /> Original TXT
            </button>
            <button type="button" onClick={() => copyText(job.translated_text, setCopiedTranslated)} disabled={!hasTranslated} className="inline-flex items-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-sm font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50">
              {copiedTranslated ? <CheckCircle2 size={16} className="text-emerald-600" /> : <Copy size={16} />}
              {copiedTranslated ? "Copied" : "Copy translated"}
            </button>
            <button type="button" onClick={() => downloadText(job.filename, job.translated_text, "translated")} disabled={!hasTranslated} className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50">
              <Download size={16} /> Translated TXT
            </button>
          </div>
        </div>
      </div>

      <div className={`grid gap-6 ${view === "both" ? "lg:grid-cols-2" : "grid-cols-1"}`}>
        {(view === "both" || view === "stacked" || view === "original") && (
          <TextBlock
            title="Original extracted text"
            text={job.original_text}
            empty={isActive ? "Text appears here as pages are analysed." : "No text was extracted from this PDF."}
          />
        )}
        {(view === "both" || view === "stacked" || view === "translated") && (
          <TextBlock
            title="Translated text"
            text={job.translated_text}
            empty={
              isActive
                ? "Translation appears here as elements are processed."
                : job.error
                  ? "No translated text was produced. The original text is preserved."
                  : "No translated text is available."
            }
          />
        )}
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold text-slate-900">Page-by-page results</h3>
          <span className="text-xs text-slate-500">{pages.length} page(s)</span>
        </div>
        <div className="mt-4 space-y-4">
          {pagesToShow.map((page) => (
            <div key={page.page_number} className="rounded-xl border border-slate-200 bg-slate-50/60 p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                <h4 className="text-sm font-semibold text-slate-800">Page {page.page_number}</h4>
                <div className="flex flex-wrap gap-2">
                  <span className={`rounded-full px-2.5 py-1 text-xs font-medium ${pageTypeTone(page.page_type)}`}>
                    {pageTypeLabel(page.page_type)}
                  </span>
                  {page.ocr_used && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-xs font-medium text-amber-700">
                      <ScanLine size={13} /> OCR {formatConfidence(page.ocr_confidence) || ""}
                    </span>
                  )}
                  <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
                    {page.translated_elements}/{page.element_count} translated
                  </span>
                  {page.failed_elements > 0 && (
                    <span className="rounded-full bg-red-100 px-2.5 py-1 text-xs font-medium text-red-700">
                      {page.failed_elements} failed
                    </span>
                  )}
                </div>
              </div>
              {page.warnings?.length > 0 && (
                <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                  {page.warnings.map((warning, index) => (
                    <p key={index} className="break-words">{warning}</p>
                  ))}
                </div>
              )}
              {view === "both" ? (
                <div className="grid gap-4 lg:grid-cols-2">
                  <MiniText title="Original" text={page.original_text} />
                  <MiniText title="Translated" text={page.translated_text || "No translated text."} />
                </div>
              ) : view === "original" ? (
                <MiniText title="Original" text={page.original_text} />
              ) : (
                <MiniText title="Translated" text={page.translated_text || "No translated text."} />
              )}
            </div>
          ))}
          {pages.length === 0 && (
            <p className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-600">
              Page results will appear after layout analysis completes.
            </p>
          )}
        </div>
        {pages.length > 20 && (
          <button
            type="button"
            onClick={() => setShowAllPages((value) => !value)}
            className="mt-4 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            {showAllPages ? "Show first 20 pages" : `Show all ${pages.length} pages`}
          </button>
        )}
      </div>
    </div>
  );
}

function TextBlock({ title, text, empty }) {
  const has = !!text?.trim();
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
        <FileText size={17} className="text-indigo-600" /> {title}
      </h3>
      <div className="mt-4 max-h-96 overflow-auto rounded-xl border border-slate-200 bg-slate-50 p-4">
        {has ? (
          <pre className="whitespace-pre-wrap break-words font-sans text-sm leading-7 text-slate-800">{text}</pre>
        ) : (
          <p className="text-sm text-slate-500">{empty}</p>
        )}
      </div>
    </div>
  );
}

function MiniText({ title, text }) {
  return (
    <div>
      <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">{title}</p>
      <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-200 bg-white p-3 font-sans text-sm leading-7 text-slate-800">
        {text || ""}
      </pre>
    </div>
  );
}

function Stat({ label, value, tone = "slate", detail = "" }) {
  const tones = {
    slate: "bg-slate-50 text-slate-900 border-slate-200",
    green: "bg-emerald-50 text-emerald-800 border-emerald-200",
    amber: "bg-amber-50 text-amber-800 border-amber-200",
    red: "bg-red-50 text-red-800 border-red-200",
  };
  return (
    <div className={`rounded-xl border px-4 py-4 ${tones[tone] || tones.slate}`}>
      <p className="text-xs font-medium uppercase tracking-wide opacity-75">{label}</p>
      <p className="mt-1 text-2xl font-semibold">{value}</p>
      {detail ? <p className="mt-1 text-xs opacity-75">{detail}</p> : null}
    </div>
  );
}

function MiniStat({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
      <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-0.5 text-sm font-semibold text-slate-800">{value}</p>
    </div>
  );
}
