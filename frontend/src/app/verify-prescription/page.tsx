"use client";
import { useState, useEffect } from "react";
export default function Verify() {
  const [message, set] = useState("Checking reference…");
  useEffect(() => {
    const code = location.hash.slice(1);
    fetch("/api/verify-prescription", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
      cache: "no-store",
    })
      .then(async (res) => {
        const data = await res.json();
        set(
          res.ok
            ? "Approval recorded · " +
                data.reference +
                " · " +
                new Date(data.approvedAt).toLocaleString()
            : data.error,
        );
      })
      .catch(() => set("Unable to check reference. Reload to retry."));
  }, []);
  return (
    <main className="max-w-lg mx-auto p-8 space-y-4">
      <h1 className="font-bold text-xl">Med-Predict · Demo prescription</h1>
      <p role="status">{message}</p>
      <p>
        This lookup confirms the reference only. It cannot verify the contents
        of a printed copy. For demonstration only.
      </p>
    </main>
  );
}
