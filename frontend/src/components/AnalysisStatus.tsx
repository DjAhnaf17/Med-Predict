import { Activity } from "lucide-react";

const tasks = {
  symptoms: ["Match symptoms", "Find guidance", "Prepare results"],
  report: ["Read document", "Identify findings", "Explain results"],
  history: ["Search records", "Rank matches", "Prepare answer"],
} as const;

// The APIs return a single response. Show the workflow without claiming
// that the server has reached any particular milestone.
export function AnalysisStatus({ kind }: { kind: keyof typeof tasks }) {
  return (
    <div role="status" className="analysis-status">
      <Activity size={18} aria-hidden="true" />
      <span className="sr-only">Analysis in progress. </span>
      <ol>
        {tasks[kind].map((label) => (
          <li key={label}>{label}</li>
        ))}
      </ol>
    </div>
  );
}
