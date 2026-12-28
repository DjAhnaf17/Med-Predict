"use client";

import Link from "next/link";
import { ArrowLeft, RefreshCw } from "lucide-react";
import { BrandLogo } from "@/components/BrandLogo";

export default function ErrorPage({ retry }: { retry: () => void }) {
  return (
    <main className="grid min-h-dvh place-items-center bg-[#f8fafc] p-5 text-[#0f2544]">
      <section className="w-full max-w-md rounded-3xl border border-slate-200 bg-white p-7 shadow-sm">
        <BrandLogo />
        <h1 className="mt-7 text-2xl font-bold">We couldn’t load this page</h1>
        <p className="mt-3 text-sm leading-6 text-slate-600">
          Try loading the page again. If you just submitted a request, check its
          status before sending it again.
        </p>
        <div className="mt-6 flex flex-wrap gap-3 text-sm font-semibold">
          <button
            type="button"
            onClick={() => retry()}
            className="flex min-h-11 items-center gap-2 rounded-xl bg-[#1246c8] px-5 text-white"
          >
            <RefreshCw size={16} /> Try again
          </button>
          <Link
            className="flex min-h-11 items-center gap-2 px-3 text-[#1246c8]"
            href="/"
          >
            <ArrowLeft size={16} /> Back home
          </Link>
        </div>
      </section>
    </main>
  );
}
