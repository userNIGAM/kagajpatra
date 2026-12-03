"use client";

import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSearch,
  Languages,
  ScanLine,
} from "lucide-react";

function downloadJson(filename, data, suffix = "layout") {
  const safeBase = (filename || "document").replace(/\.pdf$/i, "") || "document";
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeBase}-${suffix}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function statusLabel(value) {
  const labels = {
    digital: "Digital text",
    scanned: "Scanned / OCR",
    mixed: "Mixed",
    empty: "Empty",
    ocr: "OCR",
    digital_only: "Digital",
  };
  return labels[value] || value;
}

function typeTone(value) {
  if (value === "digital") return "bg-emerald-100 text-emerald-700";
  if (value === "scanned") return "bg-amber-100 text-amber-700";
  if (value === "mixed") return "bg-indigo-100 text-indigo-700";
  return "bg-slate-100 text-slate-600";
}

function formatConfidence(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export default function AnalysisPanel({ result }) {
  const [expanded, setExpanded] = useState({});
  const pages = result.pages || [];
  const totalElements = result.text_elements ?? pages.reduce((sum, p) => sum + (p.elements?.length || 0), 0);
  const digitalPages = pages.filter((p) => p.source === "digital").length;
  const ocrPages = pages.filter((p) => p.ocr_used).length;
  const mixedPages = pages.filter((p) => p.source === "mixed").length;
  const emptyPages = pages.filter((p) => p.page_type === "empty").length;
  const confidences = pages.map((p) => p.ocr_confidence).filter((v) => typeof v === "number");
  const meanConfidence = confidences.length ? confidences.reduce((a, b) => a + b, 0) / confidences.length : null;

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <div className="mb-2 inline-flex items-center gap-2 rounded-full bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700">
              <FileSearch size={14} /> Layout analysis
            </div>
            <h2 className="text-lg font-semibold text-slate-900">Document structure</h2>
            <p className="break-all text-sm text-slate-500">{result.filename}</p>
            <div className="mt-2 flex flex-wrap gap-2 text-xs">
              {result.direction && (
                <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-1 font-medium text-indigo-700">
                  <Languages size={13} /> {result.direction === "en_to_ne" ? "English → Nepali" : "Nepali → English"}
                </span>
              )}
              <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                {totalElements} text element{totalElements === 1 ? "" : "s"}
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => downloadJson(result.filename, result)}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700"
          >
            <Download size={16} /> Layout JSON
          </button>
        </div>

        <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Total pages" value={result.total_pages} />
          <Stat label="Digital pages" value={digitalPages} tone={digitalPages ? "green" : "slate"} />
          <Stat label="OCR pages" value={ocrPages} tone={ocrPages ? "amber" : "slate"} />
          <Stat label="Empty pages" value={emptyPages} tone={emptyPages ? "amber" : "slate"} />
        </div>
        {(mixedPages > 0 || meanConfidence !== null) && (
          <div className="mt-3 flex flex-wrap gap-2 text-xs text-slate-600">
            {mixedPages > 0 && <span className="rounded-full bg-slate-100 px-2.5 py-1">Mixed pages: {mixedPages}</span>}
            {meanConfidence !== null && (
              <span className="rounded-full bg-slate-100 px-2.5 py-1">Mean OCR confidence: {formatConfidence(meanConfidence)}</span>
            )}
            <span className="rounded-full bg-slate-100 px-2.5 py-1">Coordinates: {result.coordinate_space}</span>
          </div>
        )}

        {result.warnings?.length > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            <p className="flex items-center gap-2 font-medium"><AlertTriangle size={16} /> Warnings</p>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {result.warnings.map((warning, index) => (
                <li key={index} className="break-words">{warning}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <div className="space-y-4">
        {pages.map((page) => {
          const isExpanded = !!expanded[page.page_number];
          const elements = page.elements || [];
          const visible = isExpanded ? elements : elements.slice(0, 8);
          return (
            <div key={page.page_number} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Page {page.page_number}</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    {page.width} × {page.height} pt · rotation {page.rotation}° · {page.image_count} image(s) · {page.drawing_count} vector drawing(s)
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <span className={`rounded-full px-2.5 py-1 text-xs font-medium ${typeTone(page.page_type)}`}>
                    {statusLabel(page.page_type)}
                  </span>
                  {page.ocr_used && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-xs font-medium text-amber-700">
                      <ScanLine size={13} /> OCR {formatConfidence(page.ocr_confidence)}
                    </span>
                  )}
                  <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
                    {elements.length} element{elements.length === 1 ? "" : "s"}
                  </span>
                </div>
              </div>

              {page.warnings?.length > 0 && (
                <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                  {page.warnings.map((warning, index) => (
                    <p key={index} className="break-words">{warning}</p>
                  ))}
                </div>
              )}

              <div className="mt-3 space-y-2">
                {visible.map((element) => (
                  <div key={element.id} className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                      <span className="font-mono font-medium text-slate-600">{element.id}</span>
                      <span>
                        {element.source} · {element.font?.name || "font"} {element.font?.size ?? "?"} pt
                        {element.confidence > 0 ? ` · confidence ${formatConfidence(element.confidence)}` : ""}
                      </span>
                    </div>
                    <p className="mt-1 whitespace-pre-wrap break-words text-sm text-slate-800">{element.content || "(empty)"}</p>
                    <p className="mt-1 font-mono text-[11px] text-slate-400">
                      bbox {element.bbox?.map((value) => Number(value).toFixed(1)).join(", ")}
                    </p>
                  </div>
                ))}
                {elements.length === 0 && (
                  <p className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
                    No text elements were extracted from this page.
                  </p>
                )}
                {elements.length > 8 && (
                  <button
                    type="button"
                    onClick={() => setExpanded((current) => ({ ...current, [page.page_number]: !isExpanded }))}
                    className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    {isExpanded ? "Show fewer elements" : `Show all ${elements.length} elements`}
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Stat({ label, value, tone = "slate" }) {
  const tones = {
    slate: "bg-slate-50 text-slate-900 border-slate-200",
    green: "bg-emerald-50 text-emerald-800 border-emerald-200",
    amber: "bg-amber-50 text-amber-800 border-amber-200",
  };
  return (
    <div className={`rounded-xl border px-4 py-4 ${tones[tone] || tones.slate}`}>
      <p className="text-xs font-medium uppercase tracking-wide opacity-75">{label}</p>
      <p className="mt-1 text-2xl font-semibold">{value}</p>
    </div>
  );
}
