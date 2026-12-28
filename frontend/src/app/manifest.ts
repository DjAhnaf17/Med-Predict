import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    id: "/",
    name: "Med-Predict",
    short_name: "Med-Predict",
    description: "Explore symptoms, plan meals and manage doctor visits.",
    lang: "en",
    categories: ["medical", "health"],
    start_url: "/",
    scope: "/",
    display: "standalone",
    background_color: "#f8fafc",
    theme_color: "#1246c8",
    icons: [
      { src: "/icon.svg", type: "image/svg+xml", sizes: "any" },
      { src: "/apple-icon.svg", type: "image/svg+xml", sizes: "180x180" },
      { src: "/med-predict-logo.jpg", type: "image/jpeg", sizes: "512x512" },
      { src: "/app-192.png", type: "image/png", sizes: "192x192" },
      { src: "/app-512.png", type: "image/png", sizes: "512x512" },
    ],
    shortcuts: [
      { name: "Patient sign in", url: "/login" },
      { name: "Doctor sign in", url: "/doctor/login" },
    ],
  };
}
