"use client";

import { FileText, ShieldCheck } from "lucide-react";

export default function Header() {
  return (
    <header className="border-b border-slate-200/80 bg-white/80 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
            <FileText size={22} />
          </div>
          <div>
            <p className="text-xl font-semibold tracking-tight text-slate-900">Kachuwa</p>
            <p className="text-sm text-slate-500">Nepali ↔ English PDF Translation</p>
          </div>
        </div>
        <div className="hidden items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-sm text-emerald-700 sm:flex">
          <ShieldCheck size={16} />
          <span>Local processing</span>
        </div>
      </div>
    </header>
  );
}
