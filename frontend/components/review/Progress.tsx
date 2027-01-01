import { Status } from "@/components/base";
import { readResult } from "@/lib/result";
import type { JobRecord } from "@/lib/types";
import { checkLabel } from "@/lib/wording";
import styles from "./review.module.css";

const WORDS = { waiting: "Waiting", running: "Checking", done: "Done", failed: "Could not run" } as const;

export default function Progress({ job, name }: { job: JobRecord | null; name: string }) {
  const checks = job?.checks ?? [];
  const title = !job ? "Sending your file" : job.status === "queued" ? "Waiting to start" : "Checking your file";
  return (
    <section className={styles.progress} aria-live="polite">
      <h1>{title}</h1>
      <p>{name}</p>
      <ul>
        {checks.map((check) => (
          <li key={check.name}>
            <div><strong>{checkLabel(check.name)}</strong><Status tone={check.status === "failed" ? "unsure" : "none"}>{WORDS[check.status]}</Status></div>
            {check.results.length > 0 && readResult(check.results).checks.map((item) => (
              <p key={item.task}>{item.name}: <Status tone={item.wording.tone}>{item.wording.status}</Status> {item.wording.text}</p>
            ))}
          </li>
        ))}
      </ul>
    </section>
  );
}
