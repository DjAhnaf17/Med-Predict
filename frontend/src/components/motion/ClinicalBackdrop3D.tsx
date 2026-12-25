"use client";

import { useEffect, useRef } from "react";
import * as THREE from "three";

interface ClinicalBackdrop3DProps {
  subtle?: boolean;
}

export function ClinicalBackdrop3D({ subtle = false }: ClinicalBackdrop3DProps) {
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
      52,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      100
    );
    camera.position.z = 16;

    // Minimalist clinical molecular nodes
    const nodeCount = subtle ? 26 : 38;
    const group = new THREE.Group();
    scene.add(group);

    const sphereGeo = new THREE.SphereGeometry(0.16, 12, 12);
    const primaryMat = new THREE.MeshBasicMaterial({
      color: 0x1246c8,
      transparent: true,
      opacity: subtle ? 0.22 : 0.34,
    });
    const secondaryMat = new THREE.MeshBasicMaterial({
      color: 0x5c89f2,
      transparent: true,
      opacity: subtle ? 0.18 : 0.28,
    });

    interface NodeItem {
      mesh: THREE.Mesh;
      baseX: number;
      baseY: number;
      baseZ: number;
      speed: number;
      phase: number;
      amp: number;
    }

    const nodes: NodeItem[] = [];
    for (let i = 0; i < nodeCount; i++) {
      const mesh = new THREE.Mesh(
        sphereGeo,
        i % 3 === 0 ? primaryMat : secondaryMat
      );
      const x = (Math.random() - 0.5) * 26;
      const y = (Math.random() - 0.5) * 16;
      const z = (Math.random() - 0.5) * 8;
      const scale = 0.65 + Math.random() * 0.9;
      mesh.position.set(x, y, z);
      mesh.scale.setScalar(scale);
      group.add(mesh);
      nodes.push({
        mesh,
        baseX: x,
        baseY: y,
        baseZ: z,
        speed: 0.25 + Math.random() * 0.35,
        phase: Math.random() * Math.PI * 2,
        amp: 0.35 + Math.random() * 0.45,
      });
    }

    // Soft linking lines between nearby nodes (updated lazily inside one Float32Array)
    const maxDist = 5.4;
    const maxLines = nodeCount * 4;
    const linePositions = new Float32Array(maxLines * 6);
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(linePositions, 3)
    );
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x4c78e0,
      transparent: true,
      opacity: subtle ? 0.08 : 0.14,
    });
    const lines = new THREE.LineSegments(lineGeo, lineMat);
    group.add(lines);

    // Subtle wireframe torus ring for calm medical precision depth
    const ringGeo = new THREE.TorusGeometry(6.5, 0.025, 8, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x1246c8,
      transparent: true,
      opacity: subtle ? 0.06 : 0.09,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = Math.PI * 0.38;
    ring.rotation.y = Math.PI * 0.12;
    ring.position.z = -3.5;
    group.add(ring);

    const mouse = { x: 0, y: 0, tx: 0, ty: 0 };
    const onPointerMove = (e: PointerEvent) => {
      mouse.tx = (e.clientX / window.innerWidth - 0.5) * 1.1;
      mouse.ty = (e.clientY / window.innerHeight - 0.5) * 0.7;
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

    const animateScene = () => {
      rafId = requestAnimationFrame(animateScene);
      if (isHidden || !isInView) return;

      const t = clock.getElapsedTime();

      // Smooth damped parallax
      mouse.x += (mouse.tx - mouse.x) * 0.04;
      mouse.y += (mouse.ty - mouse.y) * 0.04;
      group.rotation.y = mouse.x * 0.18;
      group.rotation.x = -mouse.y * 0.14;
      ring.rotation.z = t * 0.05;

      for (let i = 0; i < nodeCount; i++) {
        const n = nodes[i];
        n.mesh.position.x = n.baseX + Math.sin(t * n.speed + n.phase) * n.amp;
        n.mesh.position.y = n.baseY + Math.cos(t * n.speed * 0.8 + n.phase) * n.amp;
      }

      let cursor = 0;
      for (let i = 0; i < nodeCount && cursor < maxLines; i++) {
        const a = nodes[i].mesh.position;
        for (let j = i + 1; j < nodeCount && cursor < maxLines; j++) {
          const b = nodes[j].mesh.position;
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dz = a.z - b.z;
          if (dx * dx + dy * dy + dz * dz < maxDist * maxDist) {
            const o = cursor * 6;
            linePositions[o] = a.x;
            linePositions[o + 1] = a.y;
            linePositions[o + 2] = a.z;
            linePositions[o + 3] = b.x;
            linePositions[o + 4] = b.y;
            linePositions[o + 5] = b.z;
            cursor++;
          }
        }
      }
      lineGeo.setDrawRange(0, cursor * 2);
      lineGeo.attributes.position.needsUpdate = true;

      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(animateScene);

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", onResize);

      sphereGeo.dispose();
      primaryMat.dispose();
      secondaryMat.dispose();
      lineGeo.dispose();
      lineMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [subtle]);

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0"
    />
  );
}
