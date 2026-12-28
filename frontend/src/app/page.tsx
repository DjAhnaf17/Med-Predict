import { SmoothScrollProvider } from "@/components/motion/SmoothScrollProvider";
import type { Metadata } from "next";
import { LandingPageClient } from "@/components/LandingPageClient";

export const metadata: Metadata = {
  title: "Med-Predict — Check Symptoms & Find Specialists",
  description:
    "Select symptoms, review clear care guidance, print visit summaries, and explore specialists across Chennai.",
};

export default function HomePage() {
  return <SmoothScrollProvider><LandingPageClient /></SmoothScrollProvider>;
}
