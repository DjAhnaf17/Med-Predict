import type { Metadata, Viewport } from "next";
import { Inter, Manrope } from "next/font/google";
import { InstallProvider } from "@/components/InstallApp";
import "./globals.css";
import "./clinical.css";
import "./auth.css";
import "./companion.css";
import "./responsive.css";
import "./dashboard.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const manrope = Manrope({
  variable: "--font-manrope",
  subsets: ["latin"],
  display: "swap",
});

export const viewport: Viewport = { themeColor: "#1246c8", interactiveWidget: "resizes-content" };

export const metadata: Metadata = {
  metadataBase: new URL("https://med-predict-psi.vercel.app"),
  appleWebApp: { capable: true, title: "Med-Predict", statusBarStyle: "default" },
  title: {
    default: "Med-Predict",
    template: "%s | Med-Predict",
  },
  description: "Symptom checker and patient dashboard for Med-Predict.",
  icons: {
    icon: [{ url: "/icon.svg", type: "image/svg+xml" }],
    shortcut: ["/icon.svg"],
    apple: [{ url: "/app-192.png", sizes: "192x192", type: "image/png" }],
  },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${manrope.variable} h-full antialiased`}
    >
      <body className="min-h-full font-sans text-[#0f2544] selection:bg-[#1246c8]/15 selection:text-[#0f2544]">
        <InstallProvider>{children}</InstallProvider>
      </body>
    </html>
  );
}
