"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Map as MapLibreMap, Marker as MapLibreMarker, Popup as MapLibrePopup } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import {
  Compass,
  ExternalLink,
  MapPin,
  Phone,
  RotateCcw,
  Star,
} from "lucide-react";
import { DoctorAvatar } from "../DoctorsPanel";
import { DEMO_DOCTORS, type StaticDemoDoctor } from "@/lib/demo-doctors";

const INITIAL_VIEW = {
  center: [80.215, 13.015] as [number, number],
  zoom: 11.15,
  pitch: 50,
  bearing: -15,
};

const NEARBY_AREAS: { name: string; lat: number; lng: number }[] = [
  { name: "Tambaram", lat: 12.9249, lng: 80.1 },
  { name: "Sholinganallur · OMR", lat: 12.901, lng: 80.2279 },
  { name: "Ambattur", lat: 13.1143, lng: 80.1548 },
  { name: "Chromepet", lat: 12.9516, lng: 80.1462 },
  { name: "Perambur", lat: 13.1143, lng: 80.2337 },
  { name: "Thiruvanmiyur · ECR", lat: 12.983, lng: 80.2594 },
];

const STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";

function esc(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function shortSpecialty(s: string): string {
  if (s.startsWith("Gastroenterologist")) return "Gastroenterologist";
  if (s.startsWith("Orthopedist")) return "Orthopedist";
  if (s.startsWith("Infectious Disease")) return "Infectious Disease";
  return s;
}

function supportsWebGL(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      canvas.getContext("webgl2") || canvas.getContext("webgl")
    );
  } catch {
    return false;
  }
}

function buildPopupHtml(doc: StaticDemoDoctor): string {
  const safeName = esc(doc.name);
  const safeSpec = esc(doc.specialty);
  const safeQual = esc(doc.qualification);
  const safeClinic = esc(doc.clinic);
  const safeArea = esc(doc.area);
  const safePhone = esc(doc.phone);
  const safeTimings = esc(doc.timings);
  const safePhoto = esc(doc.photo);
  const safeMapUrl = /^https?:\/\//i.test(doc.map_url) ? esc(doc.map_url) : "#";

  return `
    <div style="font-family:Inter,system-ui,sans-serif;width:248px;color:#0f2544;padding:2px;">
      <div style="display:flex;align-items:center;gap:10px;">
        <img src="${safePhoto}" alt="${safeName}" style="width:46px;height:46px;border-radius:9999px;object-fit:cover;object-position:top;border:2px solid #1246c8;flex-shrink:0;" />
        <div style="min-width:0;">
          <div style="display:flex;align-items:center;gap:6px;">
            <strong style="font-size:13px;line-height:1.2;color:#0f2544;">${safeName}</strong>
          </div>
          <p style="margin:2px 0 0;font-size:11px;font-weight:600;color:#1246c8;">${safeSpec}</p>
          <p style="margin:1px 0 0;font-size:10px;color:#64748b;">${safeQual}</p>
        </div>
      </div>
      <div style="margin-top:9px;padding-top:8px;border-top:1px solid #e2e8f0;font-size:11px;color:#334155;line-height:1.45;">
        <p style="margin:0;font-weight:600;color:#0f2544;">${safeClinic}</p>
        <p style="margin:2px 0 0;color:#475569;">${safeArea}</p>
        <p style="margin:2px 0 0;color:#475569;">${safeTimings}</p>
        <p style="margin:2px 0 0;color:#0f2544;font-weight:500;">${safePhone} <span style="font-size:10px;color:#64748b;">(Demo)</span></p>
      </div>
      <div style="margin-top:9px;display:flex;align-items:center;justify-content:space-between;gap:8px;">
        <span style="font-size:11px;font-weight:600;color:#b45309;">&#9733; ${doc.rating.toFixed(1)} · Demo</span>
        <a href="${safeMapUrl}" target="_blank" rel="noopener noreferrer" style="display:inline-block;padding:5px 10px;border-radius:8px;background:#1246c8;color:#ffffff;font-size:11px;font-weight:600;text-decoration:none;">Google Maps &#8599;</a>
      </div>
    </div>
  `;
}

export function ChennaiMap3D() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const doctorMarkersRef = useRef<Map<string, { marker: MapLibreMarker; popup: MapLibrePopup; el: HTMLButtonElement }>>(new Map());
  const areaMarkersRef = useRef<MapLibreMarker[]>([]);
  const activePopupRef = useRef<MapLibrePopup | null>(null);

  const [specialty, setSpecialty] = useState<string>("All");
  const [selectedId, setSelectedId] = useState<string>(DEMO_DOCTORS[0].id);
  const [webglReady, setWebglReady] = useState<boolean>(true);
  const [mapLoaded, setMapLoaded] = useState<boolean>(false);

  const specialties = useMemo(
    () => [
      "All",
      ...Array.from(new Set(DEMO_DOCTORS.map((d) => shortSpecialty(d.specialty)))),
    ],
    []
  );

  const visibleDoctors = useMemo(
    () =>
      specialty === "All"
        ? DEMO_DOCTORS
        : DEMO_DOCTORS.filter((d) => shortSpecialty(d.specialty) === specialty),
    [specialty]
  );

  const activeDoctor = useMemo(
    () =>
      visibleDoctors.find((d) => d.id === selectedId) ??
      visibleDoctors[0] ??
      DEMO_DOCTORS[0],
    [visibleDoctors, selectedId]
  );

  function getMotionDuration(ms: number): number {
    if (typeof window === "undefined") return 0;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? 0
      : ms;
  }

  function focusDoctor(doc: StaticDemoDoctor, openPopup = true) {
    setSelectedId(doc.id);
    const map = mapRef.current;
    if (!map) return;

    map.flyTo({
      center: [doc.lng, doc.lat],
      zoom: 14.1,
      pitch: 58,
      bearing: -12,
      duration: getMotionDuration(850),
      essential: true,
    });

    if (openPopup) {
      if (activePopupRef.current) {
        activePopupRef.current.remove();
        activePopupRef.current = null;
      }
      const entry = doctorMarkersRef.current.get(doc.id);
      if (entry) {
        entry.popup.setLngLat([doc.lng, doc.lat]).addTo(map);
        activePopupRef.current = entry.popup;
      }
    }
  }

  function resetView() {
    const map = mapRef.current;
    if (!map) return;
    if (activePopupRef.current) {
      activePopupRef.current.remove();
      activePopupRef.current = null;
    }
    map.flyTo({
      center: INITIAL_VIEW.center,
      zoom: INITIAL_VIEW.zoom,
      pitch: INITIAL_VIEW.pitch,
      bearing: INITIAL_VIEW.bearing,
      duration: getMotionDuration(800),
      essential: true,
    });
  }

  // Initialize MapLibre 3D map once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    if (!supportsWebGL()) {
      queueMicrotask(() => setWebglReady(false));
      return;
    }

    let cancelled = false;
    let instance: MapLibreMap | null = null;
    const doctorMarkersMap = doctorMarkersRef.current;

    async function init() {
      const maplibregl = await import("maplibre-gl");
      if (cancelled || !containerRef.current) return;

      // Serve the worker from /public so Next.js/Turbopack chunk hashing cannot 404 it.
      maplibregl.setWorkerUrl(
        new URL("/maplibre-gl-worker.mjs", window.location.origin).href
      );

      const reduced = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
      ).matches;

      instance = new maplibregl.Map({
        container: containerRef.current,
        style: STYLE_URL,
        center: INITIAL_VIEW.center,
        zoom: INITIAL_VIEW.zoom,
        pitch: reduced ? 0 : INITIAL_VIEW.pitch,
        bearing: reduced ? 0 : INITIAL_VIEW.bearing,
        maxPitch: 68,
        attributionControl: { compact: true },
        cooperativeGestures: true,
      });

      mapRef.current = instance;
      instance.addControl(
        new maplibregl.NavigationControl({ visualizePitch: true }),
        "top-right"
      );

      // Subtle area pointer labels for Greater Chennai suburbs
      NEARBY_AREAS.forEach((area) => {
        const label = document.createElement("div");
        label.className = "pointer-events-none select-none";
        label.innerHTML = `<div style="display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:9999px;background:rgba(255,255,255,0.9);border:1px solid #cbd5e1;box-shadow:0 2px 6px rgba(15,37,68,0.08);font-size:10px;font-weight:600;color:#475569;white-space:nowrap;"><span style="width:5px;height:5px;border-radius:9999px;background:#64748b;"></span>${esc(area.name)}</div>`;
        const areaMarker = new maplibregl.Marker({
          element: label,
          anchor: "center",
        })
          .setLngLat([area.lng, area.lat])
          .addTo(instance!);
        areaMarkersRef.current.push(areaMarker);
      });

      // Doctor avatar pins with popups
      DEMO_DOCTORS.forEach((doc) => {
        const el = document.createElement("button");
        el.type = "button";
        el.setAttribute("aria-label", `${doc.name}, ${doc.specialty}, ${doc.area}`);
        el.style.cssText =
          "width:42px;height:42px;border-radius:9999px;padding:2px;background:#ffffff;border:3px solid #1246c8;box-shadow:0 8px 18px rgba(18,70,200,0.32);cursor:pointer;transition:transform 180ms ease,border-color 180ms ease,box-shadow 180ms ease;overflow:hidden;display:flex;align-items:center;justify-content:center;";
        const img = document.createElement("img");
        img.src = doc.photo;
        img.alt = doc.name;
        img.style.cssText =
          "width:100%;height:100%;border-radius:9999px;object-fit:cover;object-position:top;pointer-events:none;";
        el.appendChild(img);

        const popup = new maplibregl.Popup({
          offset: 24,
          closeButton: true,
          closeOnClick: false,
          maxWidth: "280px",
        }).setHTML(buildPopupHtml(doc));

        el.addEventListener("click", (e) => {
          e.stopPropagation();
          setSelectedId(doc.id);
          if (activePopupRef.current) {
            activePopupRef.current.remove();
          }
          popup.setLngLat([doc.lng, doc.lat]).addTo(instance!);
          activePopupRef.current = popup;
          instance?.flyTo({
            center: [doc.lng, doc.lat],
            zoom: 14.1,
            pitch: reduced ? 0 : 58,
            bearing: reduced ? 0 : -12,
            duration: reduced ? 0 : 850,
            essential: true,
          });
        });

        const marker = new maplibregl.Marker({ element: el, anchor: "center" })
          .setLngLat([doc.lng, doc.lat])
          .addTo(instance!);

        doctorMarkersMap.set(doc.id, { marker, popup, el });
      });

      instance.on("load", () => {
        if (!cancelled) setMapLoaded(true);
      });

      instance.on("idle", () => {
        if (!cancelled) setMapLoaded(true);
      });

      instance.on("error", (ev) => {
        const msg = ev?.error?.message ?? "";
        if (/worker/i.test(msg)) {
          console.error("MapLibre worker error:", ev.error);
          if (!cancelled) setWebglReady(false);
        }
      });
    }

    void init().catch(() => {
      if (!cancelled) setWebglReady(false);
    });

    return () => {
      cancelled = true;
      areaMarkersRef.current.forEach((m) => m.remove());
      areaMarkersRef.current = [];
      doctorMarkersMap.forEach(({ marker, popup }) => {
        popup.remove();
        marker.remove();
      });
      doctorMarkersMap.clear();
      if (activePopupRef.current) {
        activePopupRef.current.remove();
        activePopupRef.current = null;
      }
      if (instance) {
        instance.remove();
      }
      mapRef.current = null;
    };
  }, []);

  // Sync marker visibility & active ring when specialty filter or selected doctor changes
  useEffect(() => {
    const visibleSet = new Set(visibleDoctors.map((d) => d.id));
    doctorMarkersRef.current.forEach(({ el }, id) => {
      const isVisible = visibleSet.has(id);
      el.style.display = isVisible ? "flex" : "none";
      const isSelected = id === activeDoctor?.id;
      el.style.borderColor = isSelected ? "#0f2544" : "#1246c8";
      el.style.transform = isSelected ? "scale(1.18)" : "scale(1)";
      el.style.zIndex = isSelected ? "20" : "10";
      el.style.boxShadow = isSelected
        ? "0 12px 26px rgba(15,37,68,0.42)"
        : "0 8px 18px rgba(18,70,200,0.32)";
    });
  }, [visibleDoctors, activeDoctor]);

  return (
    <div className="mt-8 space-y-4">
      {/* Filter Pills + Reset 3D Control */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          className="flex flex-wrap gap-1.5"
          role="group"
          aria-label="Filter specialists by specialty"
        >
          {specialties.map((spec) => {
            const active = specialty === spec;
            const count =
              spec === "All"
                ? DEMO_DOCTORS.length
                : DEMO_DOCTORS.filter((d) => shortSpecialty(d.specialty) === spec)
                    .length;
            return (
              <button
                key={spec}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  setSpecialty(spec);
                  if (activePopupRef.current) {
                    activePopupRef.current.remove();
                    activePopupRef.current = null;
                  }
                  if (spec === "All") {
                    resetView();
                  } else {
                    const first = DEMO_DOCTORS.find(
                      (d) => shortSpecialty(d.specialty) === spec
                    );
                    if (first) focusDoctor(first, true);
                  }
                }}
                className={`rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? "border-[#1246c8] bg-[#1246c8] text-white"
                    : "border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                {spec}
                {spec === "All" ? ` (${count})` : ""}
              </button>
            );
          })}
        </div>

        {webglReady && (
          <button
            type="button"
            onClick={resetView}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset 3D view</span>
          </button>
        )}
      </div>

      {/* Main Split: 3D Map + Scrollable 11-Doctor Directory Rail */}
      <div className="grid gap-4 lg:grid-cols-[1.45fr_0.95fr]">
        {/* Map Panel */}
        <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-100 shadow-xs">
          {webglReady ? (
            <>
              <div
                ref={containerRef}
                data-lenis-prevent
                className="h-[380px] w-full sm:h-[460px] lg:h-[540px]"
                aria-label="Interactive 3D Chennai specialists map"
              />
              {!mapLoaded && (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-100/80 text-xs font-medium text-slate-600">
                  Loading 3D Chennai map…
                </div>
              )}
              <div className="pointer-events-none absolute top-3 left-3 right-14 flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200/90 bg-white/95 px-2.5 py-1 text-[11px] font-medium text-[#0f2544] shadow-sm backdrop-blur-xs">
                  <Compass className="h-3.5 w-3.5 text-[#1246c8]" />
                  <span>3D Chennai · Drag to tilt &amp; rotate</span>
                </span>
                <span className="rounded-full border border-slate-200/90 bg-white/95 px-2.5 py-1 text-[11px] font-medium text-slate-600 shadow-sm backdrop-blur-xs">
                  {visibleDoctors.length} clinic{visibleDoctors.length === 1 ? "" : "s"} + {NEARBY_AREAS.length} nearby areas
                </span>
              </div>
            </>
          ) : (
            <div className="flex h-[320px] flex-col items-center justify-center gap-2 p-6 text-center text-sm text-slate-600">
              <MapPin className="h-6 w-6 text-[#1246c8]" />
              <p className="font-semibold text-[#0f2544]">
                3D WebGL map unavailable in this browser
              </p>
              <p className="max-w-sm text-xs text-slate-500">
                Browse all {visibleDoctors.length} Chennai demo specialists in
                the directory list and open any clinic directly in Google Maps.
              </p>
            </div>
          )}
        </div>

        {/* Scrollable Specialist Card List */}
        <div
          data-lenis-prevent
          className="max-h-[540px] space-y-2.5 overflow-y-auto rounded-2xl border border-slate-200 bg-white p-3 shadow-xs"
          aria-label="Chennai specialist list"
        >
          {visibleDoctors.map((doc) => {
            const active = activeDoctor?.id === doc.id;
            return (
              <article
                key={doc.id}
                onClick={() => focusDoctor(doc, true)}
                className={`cursor-pointer rounded-xl border p-3.5 transition ${
                  active
                    ? "border-[#1246c8] bg-[#eff4ff]/60 shadow-xs"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <div className="flex items-start gap-3">
                  <DoctorAvatar src={doc.photo} name={doc.name} size="sm" />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h3 className="truncate text-sm font-semibold text-[#0f2544]">
                          {doc.name}
                        </h3>
                        <p className="truncate text-xs font-medium text-[#1246c8]">
                          {doc.specialty}
                        </p>
                      </div>
                      <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                        Demo
                      </span>
                    </div>

                    <p className="mt-1.5 truncate text-[11px] text-slate-600">
                      {doc.clinic}
                    </p>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-500">
                      <span className="inline-flex items-center gap-1 truncate">
                        <MapPin className="h-3 w-3 shrink-0 text-[#1246c8]" />
                        {doc.area}
                      </span>
                      <span className="inline-flex items-center gap-1 font-medium text-amber-700">
                        <Star className="h-3 w-3 fill-amber-400 text-amber-400" />
                        {doc.rating.toFixed(1)}
                      </span>
                    </div>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="inline-flex items-center gap-1 text-slate-600">
                        <Phone className="h-3 w-3 shrink-0" />
                        {doc.phone}
                      </span>
                      <a
                        href={doc.map_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1 font-medium text-[#1246c8] hover:underline"
                      >
                        <span>Directions</span>
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    </div>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </div>

      {/* Nearby Greater Chennai Coverage Strip */}
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-600">
        <span className="font-semibold text-[#0f2544]">
          Nearby areas covered on map:
        </span>
        {NEARBY_AREAS.map((area) => (
          <button
            key={area.name}
            type="button"
            onClick={() => {
              const map = mapRef.current;
              if (!map) return;
              if (activePopupRef.current) {
                activePopupRef.current.remove();
                activePopupRef.current = null;
              }
              map.flyTo({
                center: [area.lng, area.lat],
                zoom: 12.6,
                pitch: getMotionDuration(1) ? 45 : 0,
                bearing: 0,
                duration: getMotionDuration(800),
                essential: true,
              });
            }}
            className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-700 transition hover:bg-[#eff4ff] hover:text-[#1246c8]"
          >
            {area.name}
          </button>
        ))}
      </div>
    </div>
  );
}
