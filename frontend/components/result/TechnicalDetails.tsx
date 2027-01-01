import { Details } from "@/components/base";
import { formatScore, type Evidence } from "@/lib/result";
import type { IntelligenceResult } from "@/lib/types";
import styles from "./result.module.css";

const MAX_ROWS = 100;

export default function TechnicalDetails({ result, evidence, fileUrl }: {
  result: IntelligenceResult;
  evidence: Evidence[];
  fileUrl: (module: string, path: string) => string | null;
}) {
  const findings = result.module_results.flatMap((module) => module.findings);
  const notes = [...new Set([
    ...findings.flatMap((finding) => finding.limitations),
    ...result.module_results.flatMap((module) => module.warnings),
  ])];
  return (
    <Details title="Technical details">
      <div className={styles.technical}>
        <p>SHA-256 of the file: <code>{result.media_sha256}</code></p>
        <h3>Evidence files</h3>
        <ul>{evidence.slice(0, MAX_ROWS).map((item) => {
          const url = fileUrl(item.module, item.path);
          return url && <li key={item.module + item.path}><a href={url} target="_blank" rel="noreferrer">{item.label}</a></li>;
        })}</ul>
        <h3>What the tool returned</h3>
        <div className={styles.scroll} tabIndex={0} role="group" aria-label="Table of findings">
          <table>
            <thead><tr><th>Task</th><th>Value</th><th>Score</th><th>Limits</th><th>Time</th><th>Model</th></tr></thead>
            <tbody>{findings.slice(0, MAX_ROWS).map((finding) => (
              <tr key={finding.finding_id}>
                <td>{finding.task}</td>
                <td>{finding.classification}</td>
                <td>{finding.score === null ? "None" : `${formatScore(finding.score)} (${finding.score_type.replaceAll("_", " ")})`}</td>
                <td>{finding.thresholds?.high === undefined ? "None" : `${finding.thresholds.low ?? 0} and ${finding.thresholds.high}`}</td>
                <td>{finding.time_start_s ?? finding.timestamp_s ?? "None"}</td>
                <td>{finding.model?.model_id}{finding.model?.revision && `, version ${finding.model.revision.slice(0, 12)}`}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        {findings.length > MAX_ROWS && <p>Showing the first {MAX_ROWS} of {findings.length} rows.</p>}
        <h3>Known limits</h3>
        <ul>{notes.map((note) => <li key={note}>{note}</li>)}</ul>
      </div>
    </Details>
  );
}
