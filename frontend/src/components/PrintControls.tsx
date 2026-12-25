"use client";

import { ArrowLeft, Printer } from "lucide-react";
import Link from "next/link";

export function PrintControls({ backHref }: { backHref: string }) {
  return (
    <div className="mb-6 flex items-center justify-between gap-3 print:hidden">
      <Link
        href={backHref}
        className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[#dce5f7] bg-white px-3.5 text-xs font-semibold text-[#3d4f69] hover:bg-[#eff4ff] hover:text-[#1246c8]"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        <span>Back</span>
      </Link>
      <button
        type="button"
        onClick={() => window.print()}
        className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[#1246c8] px-4 text-xs font-semibold text-white shadow-sm hover:bg-[#0e38a4]"
      >
        <Printer className="h-3.5 w-3.5" />
        <span>Print / Save PDF</span>
      </button>
    </div>
  );
}
