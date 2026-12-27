"use client";

import { useEffect, useRef } from "react";
import type { Map as LeafletMap } from "leaflet";
import "leaflet/dist/leaflet.css";

export interface HotspotPoint {
  area: string;
  lat: number;
  lng: number;
  bookingCount: number;
  projectedCheckCount: number;
  urgentCount: number;
  topCondition: string;
  riskScore: number;
  level: "normal" | "watch" | "surge";
  source: "recorded_bookings" | "demo_projection";
}

const LEVEL_COLORS: Record<HotspotPoint["level"], string> = {
  normal: "#14b8a6",
  watch: "#f59e0b",
  surge: "#e11d48",
};

export function AdminOutbreakMap({ hotspots }: { hotspots: HotspotPoint[] }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<LeafletMap | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function initMap() {
      if (!containerRef.current) return;
      const L = (await import("leaflet")).default;
      if (cancelled || !containerRef.current) return;

      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      }

      const map = L.map(containerRef.current, {
        center: [13.025, 80.215],
        zoom: 11,
        scrollWheelZoom: false,
      });

      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 18,
      }).addTo(map);

      hotspots.forEach((h) => {
        const color = LEVEL_COLORS[h.level];
        const radiusMeters = 700 + h.riskScore * 22;
        const circle = L.circle([h.lat, h.lng], {
          radius: radiusMeters,
          color,
          fillColor: color,
          fillOpacity: h.level === "surge" ? 0.35 : h.level === "watch" ? 0.28 : 0.2,
          weight: 2,
        }).addTo(map);

        const label =
          h.level === "surge"
            ? "SURGE ALERT"
            : h.level === "watch"
              ? "WATCH"
              : "NORMAL";
        const sourceTag =
          h.source === "recorded_bookings" ? "Bookings + Projection" : "Demo Projection";

        circle.bindPopup(`
          <div style="font-family:inherit;min-width:190px;">
            <p style="margin:0;font-weight:700;font-size:13px;color:#0f2544;">${h.area}</p>
            <p style="margin:3px 0 0;font-weight:700;font-size:11px;color:${color};">${label} · Score ${h.riskScore}/100</p>
            <p style="margin:4px 0 0;font-size:11px;color:#334155;">Top cluster: <strong>${h.topCondition}</strong></p>
            <p style="margin:2px 0 0;font-size:11px;color:#5a6b84;">Bookings: ${h.bookingCount} · Projected checks: ${h.projectedCheckCount} · Urgent: ${h.urgentCount}</p>
            <p style="margin:4px 0 0;font-size:10px;color:#64748b;">${sourceTag}</p>
          </div>
        `);
      });

      mapRef.current = map;
    }

    void initMap();
    return () => {
      cancelled = true;
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      }
    };
  }, [hotspots]);

  return (
    <div
      data-lenis-prevent
      className="overflow-hidden rounded-2xl border border-[#dce5f7] bg-white shadow-sm"
    >
      <div
        ref={containerRef}
        className="h-[380px] w-full"
        aria-label="Chennai anonymized outbreak hotspot map"
      />
    </div>
  );
}
