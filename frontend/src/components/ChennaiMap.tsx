"use client";

import { useEffect, useRef } from "react";
import type { Map as LeafletMap } from "leaflet";
import "leaflet/dist/leaflet.css";
import type { DemoDoctor } from "./DoctorsPanel";

export function ChennaiMap({ doctors }: { doctors: DemoDoctor[] }) {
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
        center: [13.0418, 80.2341],
        zoom: 12,
        scrollWheelZoom: false,
      });

      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 18,
      }).addTo(map);

      doctors.forEach((doc) => {
        const markerIcon = L.divIcon({
          className: "med-map-pin",
          html: `<div style="width:36px;height:36px;border-radius:9999px;border:3px solid #1246c8;background:#ffffff;overflow:hidden;box-shadow:0 4px 12px rgba(18,70,200,0.35);"><img src="${doc.photo}" alt="${doc.name}" style="width:100%;height:100%;object-fit:cover;object-position:top;" /></div>`,
          iconSize: [36, 36],
          iconAnchor: [18, 18],
          popupAnchor: [0, -18],
        });

        const popupHtml = `
          <div style="font-family:inherit;min-width:190px;">
            <p style="margin:0;font-weight:700;font-size:13px;color:#0f2544;">${doc.name}</p>
            <p style="margin:2px 0 0;font-weight:600;font-size:11px;color:#1246c8;">${doc.specialty}</p>
            <p style="margin:4px 0 0;font-size:11px;color:#5a6b84;">${doc.area}</p>
            <p style="margin:2px 0 0;font-size:11px;color:#0f2544;">${doc.phone} (Demo)</p>
            <a href="${doc.map_url}" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin-top:8px;padding:4px 10px;border-radius:6px;background:#1246c8;color:#ffffff;font-size:11px;font-weight:600;text-decoration:none;">Open in Google Maps</a>
          </div>
        `;

        L.marker([doc.lat, doc.lng], { icon: markerIcon })
          .addTo(map)
          .bindPopup(popupHtml);
      });

      mapRef.current = map;
    }

    initMap();
    return () => {
      cancelled = true;
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      }
    };
  }, [doctors]);

  return (
    <div
      data-lenis-prevent
      className="overflow-hidden rounded-2xl border border-[#dce5f7] bg-white shadow-sm"
    >
      <div
        ref={containerRef}
        className="h-[440px] w-full"
        aria-label="Interactive Chennai specialists map"
      />
    </div>
  );
}
