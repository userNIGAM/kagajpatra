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
import {
  downloadTranslatedPdf,
  acceptTranslationReviewItem,
  correctTranslationReviewItem,
  jobLayoutUrl,
  jobPreviewUrl,
  markTranslationReviewed,
} from "@/lib/api";

const ACTIVE_STATUSES = new Set(["queued", "analyzing", "translating", "verifying", "reconstructing"]);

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
    verifying: "Verifying translations",
    reconstructing: "Reconstructing PDF",
    completed: "Completed",
    failed: "PDF validation failed",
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
  const [reviewConfirmed, setReviewConfirmed] = useState(false);
  const [reviewSubmitting, setReviewSubmitting] = useState(false);
  const [reviewError, setReviewError] = useState("");
  const [reviewOverride, setReviewOverride] = useState(null);
  const [reviewItemsState, setReviewItemsState] = useState(
    job.translation?.review_items || []
  );
  const [reviewDrafts, setReviewDrafts] = useState({});
  const [reviewFilter, setReviewFilter] = useState("all");
  const [savingElementId, setSavingElementId] = useState("");
  const [reviewItemError, setReviewItemError] = useState("");

  useEffect(() => {
    setPreviewPage(1);
    setPreviewSource(job.download_available ? "translated" : "original");
    setPreviewError("");
    setShowAllPages(false);
    setDownloadStatus("idle");
    setDownloadError("");
    setReviewConfirmed(false);
    setReviewSubmitting(false);
    setReviewError("");
    setReviewOverride(null);
    setReviewItemsState(job.translation?.review_items || []);
    setReviewDrafts({});
    setReviewFilter("all");
    setSavingElementId("");
    setReviewItemError("");
  }, [job.job_id, job.updated_at]);

  const displayJob = reviewOverride || job;
  const pages = displayJob.pages || [];
  const analysis = displayJob.analysis || {};
  const translation =
    displayJob.translation || {};
  const reconstruction =
    displayJob.reconstruction || {};
  const validation = reconstruction.validation || {};
  const translationStatus = displayJob.translation_status || (
    translation.status === "failed" ? "failed" : translation.total ? "completed" : "pending"
  );
  const reviewStatus = displayJob.review_status || translation.review_status || "not_required";
  const validationStatus = displayJob.validation_status || validation.status || "pending";
  const reviewItems = reviewItemsState.length
    ? reviewItemsState
    : translation.review_items || [];
  const reviewRequired =
    translation.review_status === "available" ||
    translation.review_status === "required" ||
    translation.review_status === "reviewed";
  const verificationReviewRequired = !!translation.verification_review_required;
  const reviewComplete = reviewStatus === "completed" || reviewStatus === "reviewed";
  const translatedPreviewAvailable =
    displayJob.translated_preview_available || displayJob.download_available;
  const canDownload = displayJob.download_available;
  const isActive = ACTIVE_STATUSES.has(displayJob.status);
  const hasOriginal = !!displayJob.original_text?.trim();
  const hasTranslated = !!displayJob.translated_text?.trim();
  const canPreview = displayJob.preview_available && (displayJob.total_pages || analysis.total_pages || pages.length);
  const totalPages = displayJob.total_pages || analysis.total_pages || pages.length || 1;

  useEffect(() => {
    if (previewPage > totalPages) setPreviewPage(1);
  }, [previewPage, totalPages]);
  const previewUrl = jobPreviewUrl(job.job_id, previewPage, previewSource);
  const pagesToShow = showAllPages ? pages : pages.slice(0, 20);
  const warnings = displayJob.warnings || [];
  const translationWarnings = warnings.filter((warning) =>
    /translation|translated|model|ocr|legacy|font encoding|source language/i.test(
      warning
    )
  );
  const layoutWarnings = warnings.filter(
    (warning) => !translationWarnings.includes(warning)
  );
  const criticalValidationIssues = (validation.issues || []).filter(
    (issue) => issue.severity === "critical"
  );
  const isDownloading = downloadStatus === "downloading";
  const pendingReviewCount = reviewItems.filter(
    (item) => (item.review_status || "pending") === "pending"
  ).length;
  const layoutIssueIds = new Set(
    (validation.issues || [])
      .filter((issue) => issue.element_id)
      .map((issue) => issue.element_id)
  );
  const filteredReviewItems = reviewItems.filter((item) => {
    const status = item.review_status || "pending";
    if (reviewFilter === "problematic") {
      return status === "pending" || layoutIssueIds.has(item.element_id);
    }
    return reviewFilter === "all" || status === reviewFilter;
  });

  async function handleTranslatedDownload() {
    if (!canDownload || isDownloading) return;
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

  async function handleTranslationReview() {
    if (!reviewConfirmed || reviewSubmitting || pendingReviewCount > 0) return;
    setReviewSubmitting(true);
    setReviewError("");
    try {
      const updated = await markTranslationReviewed(job.job_id);
      setReviewOverride(updated);
      setReviewItemsState(updated.translation?.review_items || []);
      if (updated.translated_preview_available) setPreviewSource("translated");
      setReviewConfirmed(false);
    } catch (error) {
      setReviewError(
        error?.message || "Translation review could not be recorded."
      );
    } finally {
      setReviewSubmitting(false);
    }
  }

  async function handleAcceptTranslation(item) {
    if (savingElementId) return;
    setSavingElementId(item.element_id);
    setReviewItemError("");
    try {
      const updated = await acceptTranslationReviewItem(
        job.job_id,
        item.element_id
      );
      setReviewOverride(updated);
      setReviewItemsState(updated.translation?.review_items || []);
      setReviewConfirmed(false);
    } catch (error) {
      setReviewItemError(
        error?.message || `Could not accept ${item.element_id}.`
      );
    } finally {
      setSavingElementId("");
    }
  }

  async function handleSaveCorrection(item) {
    const translatedText =
      reviewDrafts[item.element_id] ?? item.translated_text ?? "";
    if (!translatedText.trim() || savingElementId) return;
    setSavingElementId(item.element_id);
    setReviewItemError("");
    try {
      const updated = await correctTranslationReviewItem(
        job.job_id,
        item.element_id,
        translatedText
      );
      setReviewOverride(updated);
      setReviewItemsState(updated.translation?.review_items || []);
      if (updated.translated_preview_available) setPreviewSource("translated");
      setReviewDrafts((current) => ({
        ...current,
        [item.element_id]: translatedText.trim(),
      }));
      setReviewConfirmed(false);
    } catch (error) {
      setReviewItemError(
        error?.message || `Could not save the correction for ${item.element_id}.`
      );
    } finally {
      setSavingElementId("");
    }
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <h2 className="text-lg font-semibold text-slate-900">Layout-preserving translation</h2>
            <p className="break-all text-sm text-slate-500">{displayJob.filename}</p>
            <div className="mt-2 flex flex-wrap gap-2 text-xs">
              <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-1 font-medium text-indigo-700">
                <Languages size={13} /> {dirLabel(displayJob.direction)}
              </span>
              <span className={`rounded-full px-2.5 py-1 font-medium ${statusTone(displayJob.status)}`}>
                {validationStatus === "critical"
                  ? "PDF validation failed"
                  : statusLabel(displayJob.status)}
              </span>
              <span className="rounded-full bg-emerald-50 px-2.5 py-1 font-medium text-emerald-700">
                Translation: {translationStatus}
              </span>
              <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                Review: {reviewStatus}
              </span>
              <span className={`rounded-full px-2.5 py-1 font-medium ${
                validationStatus === "critical"
                  ? "bg-red-100 text-red-700"
                  : "bg-slate-100 text-slate-700"
              }`}>
                PDF: {validationStatus}
              </span>
              {translation.provider && (
                <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                  {translation.provider} · {translation.model}
                </span>
              )}
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            {translatedPreviewAvailable && (
              <button
                type="button"
                onClick={handleTranslatedDownload}
                disabled={!canDownload || isDownloading}
                aria-busy={isDownloading}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isDownloading ? (
                  <Loader2 size={16} className="animate-spin" />
                ) : (
                  <FileDown size={16} />
                )}
                {isDownloading
                  ? "Preparing PDF…"
                  : canDownload
                    ? "Download Translated PDF"
                   : "Download unavailable"}
              </button>
            )}
            {displayJob.layout_available && (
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

        {reviewRequired && (
          <div className="mt-4 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-950">
              <p className="font-semibold">
                {reviewComplete
                ? "Human translation review recorded"
                : "Optional human review and editing"}
            </p>
            <p className="mt-1">
                Automated translation and verification can be incorrect. Review
                each source and translation
                {" to improve quality; element IDs, source text, and original bounding boxes remain unchanged. "
                  + "Review findings do not block PDF generation or download."}
            </p>
            <details className="mt-3 rounded-md border border-amber-200 bg-white/70 p-3">
              <summary className="cursor-pointer font-medium">
                Inspect {reviewItems.length} element(s) · {pendingReviewCount} pending
              </summary>
              <div className="mt-3 flex flex-wrap gap-2">
                {[
                  ["all", "All"],
                  ["problematic", "Problematic"],
                  ["pending", "Pending"],
                  ["accepted", "Accepted"],
                  ["corrected", "Corrected"],
                ].map(([filter, label]) => (
                  <button
                    key={filter}
                    type="button"
                    onClick={() => setReviewFilter(filter)}
                    aria-pressed={reviewFilter === filter}
                    className={`rounded-full border px-3 py-1 text-xs font-medium ${
                      reviewFilter === filter
                        ? "border-amber-900 bg-amber-900 text-white"
                        : "border-amber-200 bg-white text-amber-900 hover:bg-amber-100"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <ol className="mt-3 space-y-3">
                {filteredReviewItems.map((item) => {
                  const itemStatus = item.review_status || "pending";
                  const itemIssues = (validation.issues || []).filter(
                    (issue) => issue.element_id === item.element_id
                  );
                  const itemHasLayoutIssue =
                    itemIssues.length > 0 || layoutIssueIds.has(item.element_id);
                  const draft =
                    reviewDrafts[item.element_id] ?? item.translated_text ?? "";
                  const isSaving = savingElementId === item.element_id;
                  return (
                  <li
                    key={`${item.page_number}-${item.element_id}`}
                    className={`grid gap-3 rounded-md border p-3 sm:grid-cols-2 ${
                      itemHasLayoutIssue
                        ? "border-red-300 bg-red-50/60"
                        : itemStatus === "pending"
                          ? "border-amber-300 bg-white"
                          : "border-slate-200 bg-white"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 sm:col-span-2">
                      <p className="text-xs font-medium text-slate-600">
                        Page {item.page_number} · {item.element_id}
                      </p>
                      <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                        itemHasLayoutIssue
                          ? "bg-red-100 text-red-800"
                          : itemStatus === "accepted"
                            ? "bg-emerald-100 text-emerald-800"
                            : itemStatus === "corrected"
                              ? "bg-indigo-100 text-indigo-800"
                              : "bg-amber-100 text-amber-800"
                      }`}>
                        {itemHasLayoutIssue
                          ? "Layout issue"
                          : item.verification_status === "needs_review"
                            ? "Verification review"
                            : item.verification_status === "corrected"
                              ? "Model 2 corrected"
                          : itemStatus[0].toUpperCase() + itemStatus.slice(1)}
                      </span>
                    </div>
                    {itemIssues.map((issue, index) => (
                      <p
                        key={`${issue.code}-${index}`}
                        className="text-xs text-red-800 sm:col-span-2"
                      >
                        {issue.message}
                      </p>
                    ))}
                    <div>
                      <p className="font-medium text-slate-700">Source</p>
                      <p className="mt-1 whitespace-pre-wrap break-words text-slate-800">
                        {item.source_text}
                      </p>
                    </div>
                    <div>
                      <p className="font-medium text-slate-700">Translation</p>
                      {item.initial_translation &&
                        item.initial_translation !== item.translated_text && (
                          <p className="mt-1 text-xs text-slate-500">
                            Initial NLLB translation: {item.initial_translation}
                          </p>
                        )}
                      {item.machine_translation &&
                        item.machine_translation !== item.translated_text && (
                          <p className="mt-1 text-xs text-slate-500">
                            NLLB suggestion: {item.machine_translation}
                          </p>
                        )}
                      {item.proposed_translation && (
                        <div className="mt-2 rounded-md border border-indigo-200 bg-indigo-50 p-2 text-xs text-indigo-950">
                          <p className="font-semibold">
                            Gemini suggestion · {item.verification_status || "review"}
                          </p>
                          <p className="mt-1 whitespace-pre-wrap break-words">
                            {item.proposed_translation}
                          </p>
                          {item.verification_issues?.length > 0 && (
                            <p className="mt-1">
                              Review: {item.verification_issues.join("; ")}
                            </p>
                          )}
                          <button
                            type="button"
                            onClick={() =>
                              setReviewDrafts((current) => ({
                                ...current,
                                [item.element_id]: item.proposed_translation,
                              }))
                            }
                            disabled={isActive || !!savingElementId}
                            className="mt-2 rounded border border-indigo-300 bg-white px-2 py-1 font-semibold hover:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            Use Gemini suggestion
                          </button>
                        </div>
                      )}
                      {!item.proposed_translation &&
                        item.verification_issues?.length > 0 && (
                          <ul className="mt-2 list-disc pl-5 text-xs text-amber-800">
                            {item.verification_issues.map((issue, index) => (
                              <li key={`${item.element_id}-verification-${index}`}>
                                {issue}
                              </li>
                            ))}
                          </ul>
                        )}
                      <textarea
                        value={draft}
                        disabled={isActive || !!savingElementId}
                        onChange={(event) =>
                          setReviewDrafts((current) => ({
                            ...current,
                            [item.element_id]: event.target.value,
                          }))
                        }
                        rows={Math.min(5, Math.max(2, draft.split("\n").length))}
                        aria-label={`Corrected translation for ${item.element_id}`}
                        className="mt-2 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200"
                      />
                      {item.bbox && (
                        <p className="mt-1 text-xs text-slate-500">
                          Original box: {item.bbox.map((value) => Number(value).toFixed(1)).join(", ")} pt
                        </p>
                      )}
                    </div>
                    <div className="flex flex-wrap gap-2 sm:col-span-2">
                      <button
                        type="button"
                        onClick={() => handleAcceptTranslation(item)}
                        disabled={
                          isActive ||
                          !!savingElementId ||
                          itemStatus === "accepted" ||
                          draft.trim() !== (item.translated_text || "").trim()
                        }
                        className="rounded-md border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        Accept translation
                      </button>
                      <button
                        type="button"
                        onClick={() => handleSaveCorrection(item)}
                        disabled={
                          isActive ||
                          !!savingElementId ||
                          !draft.trim() ||
                          draft.trim() === (item.translated_text || "").trim()
                        }
                        className="rounded-md bg-indigo-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-800 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        {isSaving ? "Saving and revalidating…" : "Save correction"}
                      </button>
                    </div>
                  </li>
                  );
                })}
              </ol>
              {filteredReviewItems.length === 0 && (
                <p className="mt-3 text-sm text-slate-600">
                  No elements match this filter.
                </p>
              )}
              {reviewItemError && (
                <p role="alert" className="mt-3 text-red-700">
                  {reviewItemError}
                </p>
              )}
            </details>
            {reviewComplete ? (
              <p className={`mt-3 rounded-md border px-3 py-2 ${
                validation.status === "critical"
                  ? "border-red-300 bg-red-50 text-red-800"
                  : "border-emerald-200 bg-emerald-50 text-emerald-800"
              }`}>
                Translation review recorded. PDF layout validation:{" "}
                {validation.status || "not yet available"}.
                {validation.status === "critical"
                  ? " Structural layout issues remain; download availability is unchanged by human review."
                  : canDownload
                    ? " The PDF passed validation and is available for download."
                    : " The generated PDF is available for download."}
              </p>
            ) : (
              <>
                <label className="mt-3 flex items-start gap-2">
                  <input
                    type="checkbox"
                    checked={reviewConfirmed}
                    onChange={(event) => setReviewConfirmed(event.target.checked)}
                    disabled={isActive || pendingReviewCount > 0}
                    className="mt-1"
                  />
                  <span>
                    Record that I reviewed the currently listed elements. This is
                    optional and does not affect PDF generation or download.
                  </span>
                </label>
                {reviewError && (
                  <p role="alert" className="mt-2 text-red-700">{reviewError}</p>
                )}
                <button
                  type="button"
                  onClick={handleTranslationReview}
                  disabled={
                    !reviewConfirmed ||
                    isActive ||
                    reviewSubmitting ||
                    pendingReviewCount > 0
                  }
                  className="mt-3 rounded-lg bg-amber-900 px-3 py-2 font-medium text-white hover:bg-amber-800 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {reviewSubmitting
                    ? "Rebuilding and validating…"
                    : pendingReviewCount > 0
                      ? `Record review (${pendingReviewCount} pending)`
                      : verificationReviewRequired
                        ? "Record optional review"
                        : "Finish optional review"}
                </button>
              </>
            )}
          </div>
        )}

        <div className="mt-5">
          <div className="flex items-center justify-between gap-3 text-sm">
            <span className="flex items-center gap-2 font-medium text-slate-700">
              {isActive && <Loader2 size={15} className="animate-spin text-indigo-600" />}
              {displayJob.message || statusLabel(displayJob.status)}
            </span>
            <span className="shrink-0 font-mono text-xs text-slate-500">{displayJob.progress.toFixed(0)}%</span>
          </div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100">
            <div
              className={`h-full rounded-full transition-all duration-500 ${displayJob.status === "failed" ? "bg-red-500" : "bg-indigo-600"}`}
              style={{ width: `${Math.max(0, Math.min(100, displayJob.progress))}%` }}
            />
          </div>
          <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs text-slate-500">
            <span>{displayJob.pages_processed}/{displayJob.total_pages || analysis.total_pages || 0} pages processed</span>
            <span>Elapsed {formatSeconds(displayJob.elapsed_seconds)}</span>
          </div>
        </div>

        {displayJob.error && (
          <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
            <p className="font-medium">
              {translationStatus === "completed" && validationStatus === "critical"
                ? "Translation completed; PDF generation did not pass validation"
                : "Processing failed"}
            </p>
            <p className="mt-1 break-words">{displayJob.error}</p>
            {hasOriginal && (
              <p className="mt-2 text-xs">The extracted original text is preserved below and can still be downloaded.</p>
            )}
          </div>
        )}

        <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <Stat label="Pages" value={displayJob.total_pages || analysis.total_pages || 0} />
          <Stat
            label="Translated elements"
            value={`${translation.translated ?? 0}/${translation.total ?? analysis.text_elements ?? 0}`}
            tone={translation.translated ? "green" : "slate"}
          />
          <Stat
            label="OCR pages"
            value={analysis.ocr_pages ?? 0}
            tone={analysis.ocr_pages ? "amber" : "slate"}
            detail={`${analysis.ocr_low_confidence_words ?? 0} low-confidence words · ${analysis.ocr_low_resolution_pages ?? 0} low-resolution pages`}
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
          <Stat
            label="Model 2 verification"
            value={translation.verification_status || "disabled"}
            tone={
              translation.verification_status === "passed"
                ? "green"
                : translation.verification_status === "corrected"
                  ? "indigo"
                  : ["needs_review", "failed"].includes(
                      translation.verification_status
                    )
                    ? "amber"
                    : "slate"
            }
            detail={
              translation.verification_status === "disabled"
                ? "NLLB output retained"
                : `${translation.verification_corrected ?? 0} corrected · ${translation.verification_needs_review ?? 0} needs review`
            }
          />
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <MiniStat label="Inserted" value={reconstruction.elements_inserted ?? 0} />
          <MiniStat label="Skipped" value={reconstruction.elements_skipped ?? 0} />
          <MiniStat label="Output size" value={formatBytes(reconstruction.output_size)} />
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          <MiniStat
            label="Recognized text elements"
            value={analysis.text_elements ?? 0}
          />
          <MiniStat
            label="Translated elements positioned"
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
          <MiniStat
            label="OCR unchanged"
            value={validation.translated_text_elements_not_changed ?? 0}
          />
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          <MiniStat
            label="Signatures replaced"
            value={`${reconstruction.signatures_replaced ?? 0}/${analysis.signature_candidates ?? 0}`}
          />
          <MiniStat
            label="Signature review"
            value={analysis.signature_candidates_uncertain ?? 0}
          />
          <MiniStat
            label="Ambiguous language"
            value={analysis.ambiguous_language_elements ?? 0}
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

        {criticalValidationIssues.length > 0 && (
          <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
            <p className="flex items-center gap-2 font-medium">
              <AlertTriangle size={16} /> Critical PDF validation errors
            </p>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {criticalValidationIssues.slice(0, 8).map((issue, index) => (
                <li key={`${issue.code}-${index}`} className="break-words">
                  {issue.message}
                </li>
              ))}
            </ul>
            <p className="mt-2 text-xs">
              Download remains disabled until the PDF passes structural validation.
            </p>
          </div>
        )}
        {(analysis.signature_candidates_uncertain ?? 0) > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            <p className="flex items-center gap-2 font-medium">
              <AlertTriangle size={16} /> Signature review needed
            </p>
            <p className="mt-1">
              {analysis.signature_candidates_uncertain} signature candidate(s)
              were uncertain and were deliberately left unchanged. Printed names,
              labels, stamps, and handwritten notes are preserved.
            </p>
          </div>
        )}
        {(analysis.ambiguous_language_elements ?? 0) > 0 && (
          <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-700">
            <p className="font-medium">Ambiguous Devanagari content preserved</p>
            <p className="mt-1">
              {analysis.ambiguous_language_elements} element(s) could be Nepali,
              Hindi, Sanskrit, or a name. They were kept in the original script
              rather than translated without language evidence.
            </p>
          </div>
        )}
        {translationWarnings.length > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            <p className="flex items-center gap-2 font-medium">
              <AlertTriangle size={16} /> Translation warnings
            </p>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {translationWarnings.slice(0, 12).map((warning, index) => (
                <li key={index} className="break-words">{warning}</li>
              ))}
            </ul>
          </div>
        )}
        {layoutWarnings.length > 0 && (
          <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-700">
            <p className="font-medium">Layout warnings</p>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {layoutWarnings.slice(0, 12).map((warning, index) => (
                <li key={index} className="break-words">{warning}</li>
              ))}
            </ul>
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
                  disabled={!translatedPreviewAvailable}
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
            <button type="button" onClick={() => copyText(displayJob.original_text, setCopiedOriginal)} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">
              {copiedOriginal ? <CheckCircle2 size={16} className="text-emerald-600" /> : <Copy size={16} />}
              {copiedOriginal ? "Copied" : "Copy original"}
            </button>
            <button type="button" onClick={() => downloadText(displayJob.filename, displayJob.original_text, "original")} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">
              <Download size={16} /> Original TXT
            </button>
            <button type="button" onClick={() => copyText(displayJob.translated_text, setCopiedTranslated)} disabled={!hasTranslated} className="inline-flex items-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-sm font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50">
              {copiedTranslated ? <CheckCircle2 size={16} className="text-emerald-600" /> : <Copy size={16} />}
              {copiedTranslated ? "Copied" : "Copy translated"}
            </button>
            <button type="button" onClick={() => downloadText(displayJob.filename, displayJob.translated_text, "translated")} disabled={!hasTranslated} className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50">
              <Download size={16} /> Translated TXT
            </button>
          </div>
        </div>
      </div>

      <div className={`grid gap-6 ${view === "both" ? "lg:grid-cols-2" : "grid-cols-1"}`}>
        {(view === "both" || view === "stacked" || view === "original") && (
          <TextBlock
            title="Original extracted text"
            text={displayJob.original_text}
            empty={isActive ? "Text appears here as pages are analysed." : "No text was extracted from this PDF."}
          />
        )}
        {(view === "both" || view === "stacked" || view === "translated") && (
          <TextBlock
            title="Translated text"
            text={displayJob.translated_text}
            empty={
              isActive
                ? "Translation appears here as elements are processed."
                : displayJob.error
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
                      {page.ocr_languages ? ` · ${page.ocr_languages}` : ""}
                      {page.ocr_detected_language
                        ? ` · detected ${page.ocr_detected_language}`
                        : ""}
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
                  {page.ocr_used && (
                    <p className="mt-1">
                      {page.ocr_low_confidence_words ?? 0} low-confidence word(s)
                      {page.ocr_effective_dpi
                        ? ` · ${page.ocr_effective_dpi} effective DPI`
                        : ""}
                      {(page.ocr_invalid_bbox_words ?? 0) > 0
                        ? ` · ${page.ocr_invalid_bbox_words} invalid box(es)`
                        : ""}
                      {(page.ocr_clipped_bbox_words ?? 0) > 0
                        ? ` · ${page.ocr_clipped_bbox_words} clipped box(es)`
                        : ""}
                      {page.ocr_preprocessing?.length
                        ? ` · preprocessing: ${page.ocr_preprocessing.join(", ")}`
                        : ""}
                    </p>
                  )}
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
