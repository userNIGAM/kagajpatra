"use client";

import { useRef, useState } from "react";
import { FileUp, Trash2, UploadCloud, FileText } from "lucide-react";

const MAX_MB = 25;
const MAX_BYTES = MAX_MB * 1024 * 1024;

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function UploadPanel({ file, onFileSelect, onClear, disabled }) {
  const inputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [localError, setLocalError] = useState("");

  const validate = (f) => {
    if (!f) return "No file selected.";
    const isPdf = f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf");
    if (!isPdf) return "Unsupported file type. Please upload a PDF file.";
    if (f.size > MAX_BYTES) return `File too large. Maximum allowed size is ${MAX_MB} MB.`;
    if (f.size === 0) return "The selected file is empty.";
    return "";
  };

  const handleFile = (f) => {
    const err = validate(f);
    if (err) {
      setLocalError(err);
      onClear();
      return;
    }
    setLocalError("");
    onFileSelect(f);
  };

  const onInputChange = (e) => {
    const f = e.target.files?.[0];
    if (f) handleFile(f);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    if (disabled) return;
    const f = e.dataTransfer.files?.[0];
    if (f) handleFile(f);
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Upload PDF</h2>
          <p className="text-sm text-slate-500">Select a PDF document for extraction or translation.</p>
        </div>
        <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
          Max {MAX_MB} MB
        </span>
      </div>

      <div
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setDragActive(true); }}
        onDragLeave={() => setDragActive(false)}
        onDrop={onDrop}
        className={`relative rounded-xl border-2 border-dashed p-8 text-center transition ${
          dragActive ? "border-indigo-400 bg-indigo-50/50" : "border-slate-200 bg-slate-50/50"
        } ${disabled ? "opacity-70" : "hover:border-indigo-300 hover:bg-indigo-50/30"}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          className="hidden"
          onChange={onInputChange}
          disabled={disabled}
        />
        <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-indigo-100 text-indigo-600">
          <UploadCloud size={28} />
        </div>
        <p className="text-base font-medium text-slate-800">Drag and drop your PDF here</p>
        <p className="mt-1 text-sm text-slate-500">or browse from your computer</p>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={disabled}
          className="mt-5 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <FileUp size={16} /> Browse files
        </button>
        <p className="mt-4 text-xs text-slate-400">PDF files only. Clear upload limit: {MAX_MB} MB.</p>
      </div>

      {localError && (
        <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {localError}
        </div>
      )}

      {file && !localError && (
        <div className="mt-4 flex items-center justify-between gap-4 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-white text-indigo-600 border border-slate-200">
              <FileText size={20} />
            </div>
            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-slate-800">{file.name}</p>
              <p className="text-xs text-slate-500">{formatBytes(file.size)}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => { setLocalError(""); onClear(); if (inputRef.current) inputRef.current.value = ""; }}
            disabled={disabled}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Trash2 size={15} /> Remove
          </button>
        </div>
      )}
    </div>
  );
}
