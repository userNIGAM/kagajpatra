"use client";

import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ArrowRight,
  Cpu,
  FileSearch,
  Languages,
  ScanLine,
  Sparkles,
} from "lucide-react";
import Header from "@/components/Header";
import UploadPanel from "@/components/UploadPanel";
import ResultsPanel from "@/components/ResultsPanel";
import {
  analyzePdf,
  createTranslationJob,
  extractPdf,
  getTranslationJob,
  getTranslationStatus,
  ApiError,
} from "@/lib/api";

const DIRS = [
  { id: "ne_to_en", label: "Translate to English", pair: "Nepali → English" },
  { id: "en_to_ne", label: "Translate to Nepali", pair: "English → Nepali" },
];

const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled"]);
const MAX_STATUS_POLL_ERRORS = 5;

export default function Home() {
  const [file, setFile] = useState(null);
  const [direction, setDirection] = useState("ne_to_en");
  const [busy, setBusy] = useState(false);
  const [loadingAction, setLoadingAction] = useState("");
  const [result, setResult] = useState(null);
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [canRetryPolling, setCanRetryPolling] = useState(false);
  const [pollAttempt, setPollAttempt] = useState(0);
  const [mode, setMode] = useState("translate");
  const [modelStatus, setModelStatus] = useState(null);
  const [statusError, setStatusError] = useState("");
  const activeJobId = useRef(null);

  const jobActive = !!job && !TERMINAL_STATUSES.has(job.status);
  const loading = busy || jobActive;

  const refreshModelStatus = async () => {
    try {
      setModelStatus(await getTranslationStatus());
      setStatusError("");
    } catch {
      setStatusError("Backend status unavailable. Start the FastAPI server to translate.");
    }
  };

  useEffect(() => {
    refreshModelStatus();
  }, []);

  useEffect(() => {
    const jobId = job?.job_id;
    if (!jobId) return undefined;
    activeJobId.current = jobId;
    let cancelled = false;
    let timer = null;
    let consecutiveErrors = 0;
    const abortController = new AbortController();

    const poll = async () => {
      if (cancelled || activeJobId.current !== jobId) return;
      try {
        const next = await getTranslationJob(
          jobId,
          false,
          abortController.signal
        );
        if (cancelled || activeJobId.current !== jobId) return;
        setJob(next);
        setPollError("");
        setCanRetryPolling(false);
        consecutiveErrors = 0;
        if (TERMINAL_STATUSES.has(next.status)) {
          // Fetch the full text once the job is finished so polling stays light.
          try {
            const full = await getTranslationJob(
              jobId,
              true,
              abortController.signal
            );
            if (!cancelled && activeJobId.current === jobId) setJob(full);
          } catch (err) {
            if (!cancelled && activeJobId.current === jobId) {
              setCanRetryPolling(false);
              setPollError(
                err instanceof ApiError
                  ? `Could not load the final text: ${err.message}`
                  : "Could not load the final translated text."
              );
            }
          } finally {
            if (!cancelled && activeJobId.current === jobId) {
              refreshModelStatus();
            }
          }
          return;
        }
        timer = setTimeout(poll, 1200);
      } catch (err) {
        if (cancelled || activeJobId.current !== jobId) return;
        if (err instanceof ApiError && (err.status === 404 || err.status === 410)) {
          setCanRetryPolling(false);
          setJob((current) =>
            current
              ? {
                  ...current,
                  status: "failed",
                  stage: "failed",
                  message: "The job could not be found. It may have expired.",
                  error: "This job expired or is no longer available. Please start a new translation.",
                }
              : current
          );
          refreshModelStatus();
          return;
        }
        setPollError(
          err instanceof ApiError
            ? `Live progress is temporarily unavailable: ${err.message}`
            : "Live progress is temporarily unavailable."
        );
        consecutiveErrors += 1;
        if (consecutiveErrors >= MAX_STATUS_POLL_ERRORS) {
          setCanRetryPolling(true);
          setPollError(
            `Live progress is unavailable after ${MAX_STATUS_POLL_ERRORS} attempts. The job may still be running; retry to reconnect.`
          );
          return;
        }
        timer = setTimeout(poll, 2500);
      }
    };

    timer = setTimeout(poll, 500);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      abortController.abort();
      if (activeJobId.current === jobId) activeJobId.current = null;
    };
  }, [job?.job_id, pollAttempt]);

  const resetOutputs = () => {
    setResult(null);
    setJob(null);
    setError("");
    setPollError("");
    setCanRetryPolling(false);
  };

  const handleFileSelect = (f) => {
    resetOutputs();
    setFile(f);
  };

  const handleClear = () => {
    resetOutputs();
    setFile(null);
  };

  const run = async (action, dir = direction) => {
    if (!file || loading) return;
    setBusy(true);
    setLoadingAction(action);
    setError("");
    setPollError("");
    setCanRetryPolling(false);
    setResult(null);
    setJob(null);
    setMode(action);
    try {
      if (action === "extract") {
        const data = await extractPdf(file);
        setResult({ type: "extract", ...data });
      } else if (action === "analyze") {
        const data = await analyzePdf(file, dir, true);
        setResult({ type: "analysis", ...data });
      } else {
        const created = await createTranslationJob(file, dir);
        setJob(created);
      }
    } catch (err) {
      setResult(null);
      setJob(null);
      setError(err instanceof ApiError ? err.message : "An unexpected error occurred.");
    } finally {
      setBusy(false);
      setLoadingAction("");
      refreshModelStatus();
    }
  };

  const selectedDir = DIRS.find((d) => d.id === direction);
  const panelResult = job ? { type: "job", job } : result;

  return (
    <div className="min-h-screen bg-[#f5f7fb] text-slate-900">
      <Header />
      <main className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8 lg:py-14">
        <motion.section initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }} className="mb-10 grid gap-6 lg:grid-cols-[1.2fr_0.8fr] lg:items-end">
          <div>
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-sm font-medium text-indigo-700">
              <Sparkles size={15} /> Nepali ↔ English PDF translation
            </div>
            <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-slate-950 sm:text-5xl">Kachuwa Translation Engine.</h1>
            <p className="mt-4 max-w-2xl text-base leading-7 text-slate-600 sm:text-lg">
              Upload a PDF, translate its text in place, and download a reconstructed PDF. Digital and scanned pages are analysed, text is replaced without moving the document, and images, logos, signatures, tables and vector graphics stay in the original layout.
            </p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-start gap-3">
              <div className="rounded-lg bg-indigo-100 p-2.5 text-indigo-600"><FileSearch size={20} /></div>
              <div>
                <p className="font-medium text-slate-900">Layout preservation</p>
                <p className="mt-1 text-sm leading-6 text-slate-500">
                  Digital pages keep their original layout; scanned pages use Tesseract OCR and covered raster text. Every compromise (font shrink, overflow, low OCR confidence) is reported as a warning instead of being hidden.
                </p>
              </div>
            </div>
          </div>
        </motion.section>

        <div className="grid gap-6 lg:grid-cols-[0.95fr_1.05fr]">
          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35, delay: 0.05 }} className="space-y-6">
            <UploadPanel file={file} onFileSelect={handleFileSelect} onClear={handleClear} disabled={loading} />

            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="flex items-center gap-2 text-slate-900"><Languages size={18} className="text-indigo-600" /><h2 className="text-lg font-semibold">Translation direction</h2></div>
              <p className="mt-1 text-sm text-slate-500">Select the direction before translating. Selected: <span className="font-medium text-slate-700">{selectedDir?.pair}</span></p>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                {DIRS.map((d) => (
                  <button key={d.id} type="button" onClick={() => setDirection(d.id)} disabled={loading} className={`rounded-xl border px-4 py-3 text-left transition ${direction === d.id ? "border-indigo-300 bg-indigo-50 text-indigo-900" : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"} disabled:opacity-60`}>
                    <div className="text-sm font-semibold">{d.label}</div>
                    <div className="text-xs opacity-75">{d.pair}</div>
                  </button>
                ))}
              </div>

              <div className="mt-4 flex items-start justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3">
                <div className="flex min-w-0 items-start gap-2">
                  <Cpu size={16} className="mt-0.5 shrink-0 text-indigo-600" />
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-800">Translation engine</p>
                    {modelStatus ? (
                      <p className="truncate text-xs text-slate-500" title={modelStatus.detail}>
                        {modelStatus.model} · {modelStatus.device.toUpperCase()} · {modelStatus.loaded ? "loaded" : "loads on first request"}
                      </p>
                    ) : statusError ? (
                      <p className="text-xs text-red-600">{statusError}</p>
                    ) : (
                      <p className="text-xs text-slate-500">Checking backend…</p>
                    )}
                  </div>
                </div>
                {modelStatus && (
                  <span className={`shrink-0 rounded-full px-2.5 py-1 text-xs font-medium ${modelStatus.loaded ? "bg-emerald-100 text-emerald-700" : "bg-amber-100 text-amber-700"}`}>
                    {modelStatus.loaded ? "Ready" : "Not loaded"}
                  </span>
                )}
              </div>
              {modelStatus?.dependencies_available === false && (
                <p className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                  Translation dependencies are missing on the backend. Install requirements-translation.txt before translating.
                </p>
              )}

              <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:flex-wrap">
                <button type="button" onClick={() => run("translate", direction)} disabled={!file || loading} className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50">
                  {loading && loadingAction === "translate" ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />Starting…</> : <>{selectedDir?.label} <ArrowRight size={16} /></>}
                </button>
                <button type="button" onClick={() => run("analyze", direction)} disabled={!file || loading} className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white px-5 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50">
                  {loading && loadingAction === "analyze" ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-slate-700" />Analysing…</> : <><FileSearch size={16} /> Analyze Layout</>}
                </button>
                <button type="button" onClick={() => run("extract")} disabled={!file || loading} className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white px-5 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50">
                  {loading && loadingAction === "extract" ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-slate-700" />Extracting…</> : <>Extract Text Only</>}
                </button>
                {job && TERMINAL_STATUSES.has(job.status) && (
                  <button type="button" onClick={() => { const opposite = direction === "ne_to_en" ? "en_to_ne" : "ne_to_en"; setDirection(opposite); run("translate", opposite); }} disabled={!file || loading} className="inline-flex items-center justify-center gap-2 rounded-xl border border-indigo-200 bg-indigo-50 px-5 py-3 text-sm font-semibold text-indigo-700 hover:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-50">
                    Translate again in opposite direction
                  </button>
                )}
              </div>
              {!file && !loading && <p className="mt-3 flex items-center gap-2 text-sm text-slate-500"><AlertCircle size={15} /> Select a PDF file to enable analysis, extraction, or translation.</p>}
              {loading && (
                <p className="mt-3 flex items-start gap-2 text-sm text-slate-500">
                  <ScanLine size={15} className="mt-0.5 shrink-0" />
                  Processing uses real backend phases: layout analysis/OCR, element translation, then PDF reconstruction. The first run can download about 2.46 GB and may take several minutes to load the model.
                </p>
              )}
            </div>
          </motion.div>

          <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35, delay: 0.1 }} className="space-y-4">
            {pollError && (
              <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
                {pollError}
                {canRetryPolling && (
                  <button
                    type="button"
                    onClick={() => {
                      setCanRetryPolling(false);
                      setPollError("");
                      setPollAttempt((attempt) => attempt + 1);
                    }}
                    className="ml-2 font-semibold underline underline-offset-2"
                  >
                    Retry status
                  </button>
                )}
              </div>
            )}
            <ResultsPanel result={panelResult} error={error} mode={mode} />
          </motion.div>
        </div>
      </main>
    </div>
  );
}
