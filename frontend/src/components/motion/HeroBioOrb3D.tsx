"use client";

import { useEffect, useRef, type MutableRefObject } from "react";
import * as THREE from "three";

export type BioOrbMood = "calm" | "elevated" | "urgent";

interface HeroBioOrb3DProps {
  scrollProgressRef?: MutableRefObject<number>;
  accentLevelRef?: MutableRefObject<BioOrbMood>;
}

const MOOD_PALETTES: Record<
  BioOrbMood,
  { wire: number; node: number; core: number; ring1: number; pulseSpeed: number }
> = {
  calm: {
    wire: 0x22d3ee,
    node: 0x5eead4,
    core: 0x1d4ed8,
    ring1: 0x22d3ee,
    pulseSpeed: 1.15,
  },
  elevated: {
    wire: 0x14b8a6,
    node: 0x6ee7b7,
    core: 0x0f766e,
    ring1: 0x2dd4bf,
    pulseSpeed: 1.55,
  },
  urgent: {
    wire: 0xf59e0b,
    node: 0xfda4af,
    core: 0xbe123c,
    ring1: 0xfb923c,
    pulseSpeed: 2.35,
  },
};

export function HeroBioOrb3D({
  scrollProgressRef,
  accentLevelRef,
}: HeroBioOrb3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const prefersReduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;
    if (prefersReduced) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
      });
    } catch {
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setClearColor(0x000000, 0);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      44,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      100
    );
    camera.position.set(0, 0, 10.5);

    const root = new THREE.Group();
    scene.add(root);

    // 1. Geodesic lattice shell (detail=2 -> 162 vertices)
    const icoGeo = new THREE.IcosahedronGeometry(2.35, 2);
    const wireGeo = new THREE.WireframeGeometry(icoGeo);
    const wireMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.24,
    });
    const lattice = new THREE.LineSegments(wireGeo, wireMat);
    root.add(lattice);

    // 2. Luminous vertex nodes on the geodesic shell
    const nodeMat = new THREE.PointsMaterial({
      color: 0x5eead4,
      size: 0.09,
      transparent: true,
      opacity: 0.85,
      sizeAttenuation: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const vertexNodes = new THREE.Points(icoGeo, nodeMat);
    root.add(vertexNodes);

    // 3. Inner bio-core translucent nucleus
    const coreGeo = new THREE.IcosahedronGeometry(1.12, 1);
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0x1d4ed8,
      transparent: true,
      opacity: 0.26,
      wireframe: false,
    });
    const core = new THREE.Mesh(coreGeo, coreMat);
    root.add(core);

    const coreWireGeo = new THREE.WireframeGeometry(coreGeo);
    const coreWireMat = new THREE.LineBasicMaterial({
      color: 0x60a5fa,
      transparent: true,
      opacity: 0.45,
    });
    const coreWire = new THREE.LineSegments(coreWireGeo, coreWireMat);
    root.add(coreWire);

    // 4. Three counter-rotating orbital diagnostic rings
    const ring1Geo = new THREE.TorusGeometry(3.25, 0.018, 8, 96);
    const ring1Mat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.48,
    });
    const ring1 = new THREE.Mesh(ring1Geo, ring1Mat);
    ring1.rotation.x = Math.PI * 0.42;
    ring1.rotation.y = Math.PI * 0.14;
    root.add(ring1);

    const ring2Geo = new THREE.TorusGeometry(3.75, 0.014, 8, 96);
    const ring2Mat = new THREE.MeshBasicMaterial({
      color: 0x3b82f6,
      transparent: true,
      opacity: 0.34,
    });
    const ring2 = new THREE.Mesh(ring2Geo, ring2Mat);
    ring2.rotation.x = -Math.PI * 0.32;
    ring2.rotation.y = Math.PI * 0.26;
    root.add(ring2);

    const ring3Geo = new THREE.TorusGeometry(4.2, 0.01, 6, 96);
    const ring3Mat = new THREE.MeshBasicMaterial({
      color: 0x14b8a6,
      transparent: true,
      opacity: 0.22,
    });
    const ring3 = new THREE.Mesh(ring3Geo, ring3Mat);
    ring3.rotation.x = Math.PI * 0.2;
    ring3.rotation.z = Math.PI * 0.3;
    root.add(ring3);

    // 5. Minimal particle dust field (180 points)
    const dustCount = 180;
    const dustPos = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i++) {
      const radius = 3.1 + Math.random() * 4.4;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      dustPos[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
      dustPos[i * 3 + 1] = radius * Math.sin(phi) * Math.sin(theta);
      dustPos[i * 3 + 2] = radius * Math.cos(phi);
    }
    const dustGeo = new THREE.BufferGeometry();
    dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
    const dustMat = new THREE.PointsMaterial({
      color: 0x93c5fd,
      size: 0.045,
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const dust = new THREE.Points(dustGeo, dustMat);
    scene.add(dust);

    const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
    const onPointerMove = (e: PointerEvent) => {
      pointer.tx = (e.clientX / window.innerWidth - 0.5) * 2;
      pointer.ty = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    const onResize = () => {
      if (!container) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize, { passive: true });

    let rafId = 0;
    let isHidden = document.hidden;
    let isInView = true;
    const clock = new THREE.Clock();
    const targetWire = new THREE.Color(MOOD_PALETTES.calm.wire);
    const targetNode = new THREE.Color(MOOD_PALETTES.calm.node);
    const targetCore = new THREE.Color(MOOD_PALETTES.calm.core);
    const targetRing = new THREE.Color(MOOD_PALETTES.calm.ring1);
    let currentSpeed = MOOD_PALETTES.calm.pulseSpeed;
    let phase = 0;
    let prevT = 0;

    const observer = new IntersectionObserver(
      (entries) => {
        isInView = entries[0]?.isIntersecting ?? true;
      },
      { threshold: 0.01 }
    );
    observer.observe(container);

    const onVisibility = () => {
      isHidden = document.hidden;
    };
    document.addEventListener("visibilitychange", onVisibility);

    const render = () => {
      rafId = requestAnimationFrame(render);
      if (isHidden || !isInView) return;

      const t = clock.getElapsedTime();
      const dt = Math.min(0.05, Math.max(0, t - prevT));
      prevT = t;
      const scrollP = scrollProgressRef ? scrollProgressRef.current : 0;
      const mood = accentLevelRef ? accentLevelRef.current : "calm";
      const pal = MOOD_PALETTES[mood];

      // Zero-re-render smooth color + speed lerp driven by symptom preview ref
      targetWire.setHex(pal.wire);
      targetNode.setHex(pal.node);
      targetCore.setHex(pal.core);
      targetRing.setHex(pal.ring1);
      wireMat.color.lerp(targetWire, 0.05);
      nodeMat.color.lerp(targetNode, 0.05);
      coreMat.color.lerp(targetCore, 0.05);
      ring1Mat.color.lerp(targetRing, 0.05);
      currentSpeed += (pal.pulseSpeed - currentSpeed) * 0.05;
      phase += dt * currentSpeed;

      // Smooth damped pointer parallax
      pointer.x += (pointer.tx - pointer.x) * 0.045;
      pointer.y += (pointer.ty - pointer.y) * 0.045;

      // Gentle breathing pulse reacting to severity mood
      const breathe = 1 + Math.sin(phase) * (mood === "urgent" ? 0.042 : 0.025);
      const scrollScale = Math.max(0.72, 1 - scrollP * 0.24);
      root.scale.setScalar(breathe * scrollScale);

      root.rotation.y = t * 0.12 + pointer.x * 0.28 + scrollP * 0.9;
      root.rotation.x = -pointer.y * 0.2 + scrollP * 0.3;

      core.rotation.y = -t * (mood === "urgent" ? 0.42 : 0.28);
      core.rotation.x = t * 0.16;
      coreWire.rotation.copy(core.rotation);

      ring1.rotation.z = t * 0.22;
      ring2.rotation.z = -t * 0.17;
      ring3.rotation.y = t * 0.11;

      dust.rotation.y = -t * 0.04 + pointer.x * 0.08;
      dust.rotation.x = pointer.y * 0.05;

      // Fade smoothly as hero scrolls out
      const fade = Math.max(0, 1 - scrollP * 1.15);
      container.style.opacity = String(fade);

      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", onResize);

      icoGeo.dispose();
      wireGeo.dispose();
      wireMat.dispose();
      nodeMat.dispose();
      coreGeo.dispose();
      coreMat.dispose();
      coreWireGeo.dispose();
      coreWireMat.dispose();
      ring1Geo.dispose();
      ring1Mat.dispose();
      ring2Geo.dispose();
      ring2Mat.dispose();
      ring3Geo.dispose();
      ring3Mat.dispose();
      dustGeo.dispose();
      dustMat.dispose();
      renderer.dispose();

      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [scrollProgressRef, accentLevelRef]);

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className="pointer-events-none h-full w-full will-change-[transform,opacity]"
    />
  );
}
