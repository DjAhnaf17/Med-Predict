"use client";

import { useState } from "react";
import { Loader2, LogOut } from "lucide-react";

interface LogoutButtonProps {
  variant?: "sidebar" | "button";
}

export function LogoutButton({ variant = "sidebar" }: LogoutButtonProps) {
  const [isLoading, setIsLoading] = useState(false);

  async function handleLogout() {
    setIsLoading(true);
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        cache: "no-store",
      });
    } finally {
      // Clear any client storage and force a full page reload to wipe all React & router cache state
      try {
        sessionStorage.clear();
      } catch {}
      window.location.replace("/login");
    }
  }

  if (variant === "sidebar") {
    return (
      <button
        type="button" aria-label="Logout" title="Logout"
        onClick={handleLogout}
        disabled={isLoading}
        className="flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium text-[#3d4f69] transition hover:bg-[#fef1ee] hover:text-[#c23f28] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 disabled:opacity-60"
      >
        {isLoading ? (
          <Loader2 className="h-[18px] w-[18px] animate-spin" aria-hidden="true" />
        ) : (
          <LogOut className="h-[18px] w-[18px]" aria-hidden="true" />
        )}
        <span>Logout</span>
      </button>
    );
  }

  return (
    <button
      type="button" aria-label="Logout" title="Logout"
      onClick={handleLogout}
      disabled={isLoading}
      className="inline-flex h-9 items-center justify-center gap-2 rounded-lg border border-[#dce5f7] bg-white px-3.5 text-xs font-semibold text-[#3d4f69] transition hover:border-[#f2b5a8] hover:bg-[#fef1ee] hover:text-[#c23f28] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 disabled:opacity-60"
    >
      {isLoading ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
      ) : (
        <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
      )}
      <span>Logout</span>
    </button>
  );
}
