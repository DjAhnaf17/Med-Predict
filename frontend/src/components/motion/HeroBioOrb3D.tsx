"use client";

import { useEffect, useRef, type MutableRefObject } from "react";
import * as THREE from "three";

interface HeroBioOrb3DProps {
  scrollProgressRef?: MutableRefObject<number>;
}

export function HeroBioOrb3D({ scrollProgressRef }: HeroBioOrb3DProps) {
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
      const scrollP = scrollProgressRef ? scrollProgressRef.current : 0;

      // Smooth damped pointer parallax
      pointer.x += (pointer.tx - pointer.x) * 0.045;
      pointer.y += (pointer.ty - pointer.y) * 0.045;

      // Gentle breathing pulse
      const breathe = 1 + Math.sin(t * 1.15) * 0.025;
      const scrollScale = Math.max(0.72, 1 - scrollP * 0.24);
      root.scale.setScalar(breathe * scrollScale);

      root.rotation.y = t * 0.12 + pointer.x * 0.28 + scrollP * 0.9;
      root.rotation.x = -pointer.y * 0.2 + scrollP * 0.3;

      core.rotation.y = -t * 0.28;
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
  }, [scrollProgressRef]);

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className="pointer-events-none h-full w-full will-change-[transform,opacity]"
    />
  );
}
