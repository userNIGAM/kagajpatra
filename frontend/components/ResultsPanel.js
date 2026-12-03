"use client";

import { useState } from "react";
import { Copy, Download, FileText, AlertTriangle, CheckCircle2, ScanLine, Languages, FileSearch } from "lucide-react";
import AnalysisPanel from "@/components/AnalysisPanel";
import JobResultsPanel from "@/components/JobResultsPanel";

function downloadText(filename, text, suffix = "extracted") {
  const safeBase = (filename || "document").replace(/\.pdf$/i, "") || "document";
  const blob = new Blob([text || ""], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeBase}-${suffix}.txt`;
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

function statusStyles(status) {
  const styles = {
    success: "bg-emerald-100 text-emerald-700",
    partial: "bg-amber-100 text-amber-700",
    failed: "bg-red-100 text-red-700",
    no_text: "bg-amber-100 text-amber-700",
  };
  return styles[status] || "bg-slate-100 text-slate-700";
}

function statusLabel(status) {
  const labels = {
    success: "Success",
    partial: "Partial",
    failed: "Failed",
    no_text: "No text",
    empty: "Empty",
    ocr_required: "OCR required",
  };
  return labels[status] || status;
}

function formatSeconds(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return null;
  return value < 1 ? "<1s" : `${value.toFixed(1)}s`;
}

export default function ResultsPanel({ result, error, mode }) {
  const [copiedOriginal, setCopiedOriginal] = useState(false);
  const [copiedTranslated, setCopiedTranslated] = useState(false);
  const [view, setView] = useState("both");

  if (error) {
    const failureTitle =
      mode === "translate"
        ? "Translation failed"
        : mode === "analyze"
          ? "Layout analysis failed"
          : "Extraction failed";
    return (
      <div className="rounded-2xl border border-red-200 bg-white p-6 shadow-sm">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 rounded-lg bg-red-100 p-2 text-red-600"><AlertTriangle size={20} /></div>
          <div>
            <h2 className="text-lg font-semibold text-slate-900">{failureTitle}</h2>
            <p className="mt-1 text-sm text-red-700">{error}</p>
          </div>
        </div>
      </div>
    );
  }

  if (!result) {
    const idleTitle =
      mode === "translate"
        ? "No translation yet"
        : mode === "analyze"
          ? "No layout analysis yet"
          : "No extraction yet";
    const IdleIcon = mode === "translate" ? Languages : mode === "analyze" ? FileSearch : FileText;
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col items-center justify-center py-10 text-center">
          <div className="mb-4 rounded-full bg-slate-100 p-4 text-slate-400">
            <IdleIcon size={28} />
          </div>
          <h2 className="text-lg font-semibold text-slate-900">{idleTitle}</h2>
          <p className="mt-2 max-w-md text-sm text-slate-500">
            Upload a PDF and choose an action to see results here.
          </p>
        </div>
      </div>
    );
  }

  if (result?.type === "analysis") {
    return <AnalysisPanel result={result} />;
  }

  if (result?.type === "job" && result.job) {
    return <JobResultsPanel job={result.job} />;
  }

  const isTranslate = result.type === "translate";
  const pages = result.pages || [];
  const pagesWithText = pages.filter((p) => !p.requires_ocr).length;
  const pagesRequiringOcr = pages.filter((p) => p.requires_ocr).length;
  const originalText = isTranslate ? result.original_text : result.extracted_text;
  const translatedText = isTranslate ? result.translated_text : "";
  const hasOriginal = !!originalText?.trim();
  const hasTranslated = !!translatedText?.trim();
  const translationError = isTranslate ? result.translation_error : null;
  const untranslatedPages = isTranslate ? result.untranslated_pages || [] : [];
  const elapsed = formatSeconds(result.elapsed_seconds);
  const pagesTranslated = isTranslate
    ? result.pages_translated ?? pages.filter((p) => p.translation_status === "success").length
    : null;
  const pagesFailed = isTranslate ? result.pages_failed ?? 0 : 0;

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">{isTranslate ? "Translation results" : "Extraction results"}</h2>
            <p className="text-sm text-slate-500 break-all">{result.filename}</p>
            {isTranslate && (
              <div className="mt-2 flex flex-wrap gap-2 text-xs">
                <span className="rounded-full bg-indigo-50 px-2.5 py-1 font-medium text-indigo-700">{dirLabel(result.direction)}</span>
                <span className={`rounded-full px-2.5 py-1 font-medium ${statusStyles(result.translation_status)}`}>Status: {statusLabel(result.translation_status)}</span>
                {result.model && <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">Model: {result.model}</span>}
              </div>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => copyText(originalText, setCopiedOriginal)} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">
              {copiedOriginal ? <CheckCircle2 size={16} className="text-emerald-600" /> : <Copy size={16} />} {copiedOriginal ? "Copied" : "Copy original"}
            </button>
            {isTranslate && (
              <button type="button" onClick={() => downloadText(result.filename, originalText, "original")} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">
                <Download size={16} /> Original TXT
              </button>
            )}
            {isTranslate && (
              <>
                <button type="button" onClick={() => copyText(translatedText, setCopiedTranslated)} disabled={!hasTranslated} className="inline-flex items-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-sm font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50">
                  {copiedTranslated ? <CheckCircle2 size={16} className="text-emerald-600" /> : <Copy size={16} />} {copiedTranslated ? "Copied" : "Copy translated"}
                </button>
                <button type="button" onClick={() => downloadText(result.filename, translatedText, "translated")} disabled={!hasTranslated} className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50">
                  <Download size={16} /> Translated TXT
                </button>
              </>
            )}
            {!isTranslate && (
              <button type="button" onClick={() => downloadText(result.filename, originalText, "extracted")} disabled={!hasOriginal} className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50">
                <Download size={16} /> Download TXT
              </button>
            )}
          </div>
        </div>

        <div className={`mt-5 grid gap-3 ${isTranslate ? "sm:grid-cols-2 lg:grid-cols-4" : "sm:grid-cols-3"}`}>
          {isTranslate ? (
            <>
              <Stat label="Pages translated" value={`${pagesTranslated}/${result.total_pages}`} tone={pagesTranslated ? "green" : "slate"} />
              <Stat label="Pages failed" value={pagesFailed} tone={pagesFailed ? "red" : "slate"} />
              <Stat label="Pages requiring OCR" value={pagesRequiringOcr} tone={pagesRequiringOcr ? "amber" : "slate"} />
              <Stat label="Translation time" value={elapsed || "—"} />
            </>
          ) : (
            <>
              <Stat label="Total pages" value={result.total_pages} />
              <Stat label="Pages with text" value={pagesWithText} tone="green" />
              <Stat label="Pages requiring OCR" value={pagesRequiringOcr} tone={pagesRequiringOcr ? "amber" : "slate"} />
            </>
          )}
        </div>

        {!hasOriginal && (
          <div className="mt-5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            No selectable text was found in this PDF. The document may be scanned or image-based.
          </div>
        )}
        {translationError && (
          <div className="mt-5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
            <p className="font-medium">Translation failed</p>
            <p className="mt-1 break-words">{translationError}</p>
            {untranslatedPages.length > 0 && (
              <p className="mt-2 text-xs font-medium">Untranslated pages: {untranslatedPages.join(", ")}</p>
            )}
            <p className="mt-2 text-xs">The extracted original text is preserved below and remains available for download.</p>
          </div>
        )}
        {isTranslate && !translationError && result.translation_status === "partial" && (
          <div className="mt-5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            <p className="font-medium">Some pages were not translated</p>
            <p className="mt-1">Successful pages are shown below. Original text is preserved for every page. Pages marked OCR needed are scanned/image-based and require OCR before translation.</p>
            {untranslatedPages.length > 0 && (
              <p className="mt-2 text-xs font-medium">Untranslated pages: {untranslatedPages.join(", ")}</p>
            )}
          </div>
        )}
        {result.warnings?.length > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            <p className="font-medium">Warnings</p>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {result.warnings.slice(0, 8).map((w, i) => <li key={i} className="break-words">{w}</li>)}
            </ul>
          </div>
        )}
      </div>

      {isTranslate && (
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex flex-wrap gap-2">
            {["both", "stacked", "original", "translated"].map((v) => (
              <button key={v} type="button" onClick={() => setView(v)} className={`rounded-lg px-3 py-2 text-sm font-medium ${view === v ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}>
                {v === "both" ? "Side by side" : v === "stacked" ? "Stacked" : v === "original" ? "Original" : "Translated"}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className={`grid gap-6 ${isTranslate && view === "both" ? "lg:grid-cols-2" : "grid-cols-1"}`}>
        {(!isTranslate || view === "both" || view === "stacked" || view === "original") && (
          <TextBlock title={isTranslate ? "Original extracted text" : "Combined extracted text"} text={originalText} empty="No selectable text available." />
        )}
        {isTranslate && (view === "both" || view === "stacked" || view === "translated") && (
          <TextBlock
            title="Translated text"
            text={translatedText}
            empty={
              !hasOriginal
                ? "No selectable text to translate."
                : translationError
                  ? "Translation failed. The original extracted text is preserved."
                  : "No translated text available."
            }
          />
        )}
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">Page-by-page results</h3>
        <div className="mt-4 space-y-4">
          {pages.map((page) => {
            const pOriginal = isTranslate ? page.original_text : page.text;
            const pTranslated = isTranslate ? page.translated_text : "";
            const pRequiresOcr = page.requires_ocr;
            const pStatus = isTranslate ? page.translation_status : (pRequiresOcr ? "ocr" : "ok");
            return (
              <div key={page.page_number} className="rounded-xl border border-slate-200 bg-slate-50/60 p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                  <h4 className="text-sm font-semibold text-slate-800">Page {page.page_number}</h4>
                  <div className="flex gap-2">
                    {pRequiresOcr ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-xs font-medium text-amber-700"><ScanLine size={13} /> OCR needed</span>
                    ) : isTranslate ? (
                      <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium ${statusStyles(pStatus)}`}>
                        {statusLabel(pStatus)}
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-1 text-xs font-medium text-emerald-700"><CheckCircle2 size={13} /> Text extracted</span>
                    )}
                  </div>
                </div>
                {pRequiresOcr ? (
                  <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">This page does not contain selectable text. OCR processing will be supported in a future version.</div>
                ) : isTranslate ? (
                  <div className={`grid gap-4 ${view === "both" ? "lg:grid-cols-2" : "grid-cols-1"}`}>
                    {(view === "both" || view === "stacked" || view === "original") && <MiniText title="Original" text={pOriginal} />}
                    {(view === "both" || view === "stacked" || view === "translated") && <MiniText title="Translated" text={pTranslated || (page.error ? `Error: ${page.error}` : "No translation.")} />}
                  </div>
                ) : (
                  <pre className="whitespace-pre-wrap break-words font-sans text-sm leading-7 text-slate-800">{pOriginal || "No text extracted."}</pre>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function TextBlock({ title, text, empty }) {
  const has = !!text?.trim();
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <h3 className="text-base font-semibold text-slate-900">{title}</h3>
      <div className="mt-4 max-h-96 overflow-auto rounded-xl border border-slate-200 bg-slate-50 p-4">
        {has ? <pre className="whitespace-pre-wrap break-words font-sans text-sm leading-7 text-slate-800">{text}</pre> : <p className="text-sm text-slate-500">{empty}</p>}
      </div>
    </div>
  );
}

function MiniText({ title, text }) {
  return (
    <div>
      <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">{title}</p>
      <pre className="whitespace-pre-wrap break-words rounded-lg border border-slate-200 bg-white p-3 font-sans text-sm leading-7 text-slate-800">{text || ""}</pre>
    </div>
  );
}

function Stat({ label, value, tone = "slate" }) {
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
    </div>
  );
}
