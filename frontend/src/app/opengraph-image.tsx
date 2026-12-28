import { ImageResponse } from "next/og";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

export const alt =
  "Med-Predict — Symptom checks, report explanations and doctor visits";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default async function SocialCard() {
  const mark = await readFile(
    join(process.cwd(), "public/app-192.png"),
    "base64",
  );
  return new ImageResponse(
    <div
      style={{
        display: "flex",
        width: "100%",
        height: "100%",
        padding: "74px 82px",
        background:
          "linear-gradient(115deg, #ffffff 10%, #ebf4ff 72%, #d8f7f5)",
        color: "#0f2544",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          fontSize: 46,
          fontWeight: 700,
          letterSpacing: -2,
        }}
      >
        {/* next/og renders this directly into a PNG. */}
        <img
          alt=""
          width={76}
          height={76}
          src={"data:image/png;base64," + mark}
          style={{ marginRight: 20 }}
        />
        Med-Predict
      </div>
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          fontSize: 88,
          fontWeight: 700,
          lineHeight: 1.08,
          letterSpacing: -4,
        }}
      >
        <span>Your health.</span>
        <span style={{ color: "#1246c8" }}>Understood better.</span>
      </div>
      <div style={{ display: "flex", fontSize: 30, color: "#314c6d" }}>
        Symptom checks · Report explanations · Doctor visits
      </div>
      <svg
        width="360"
        height="200"
        viewBox="0 0 360 200"
        style={{ position: "absolute", right: 0, top: 105 }}
      >
        <path
          d="M0 111H70L92 80L116 138L151 18L189 178L223 64L246 111H360"
          fill="none"
          stroke="#0d9488"
          strokeWidth="7"
          strokeLinejoin="round"
        />
      </svg>
    </div>,
    size,
  );
}
