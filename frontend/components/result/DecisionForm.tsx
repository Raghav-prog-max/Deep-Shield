"use client";

import { useState, type FormEvent } from "react";
import { Button, ButtonLink, Notice } from "@/components/base";
import { saveDecision } from "@/lib/api";
import type { Decision, Verdict } from "@/lib/types";
import styles from "./result.module.css";

const CHOICES: [Verdict, string][] = [["edited", "Edited"], ["not_edited", "Not edited"], ["needs_more_checks", "Needs more checks"]];

/** jobId is null for a sample case, which has no record on a server to save to. */
export default function DecisionForm({ jobId, saved, pdfUrl }: { jobId: string | null; saved?: Decision | null; pdfUrl: string }) {
  const [verdict, setVerdict] = useState<Verdict | null>(saved?.verdict ?? null);
  const [reason, setReason] = useState(saved?.reason ?? "");
  const [state, setState] = useState<"editing" | "saving" | "saved">(saved ? "saved" : "editing");
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!jobId) return;
    if (!verdict || !reason.trim()) return setError(verdict ? "Write a reason before you save." : "Choose one of the three answers before you save.");
    setError("");
    setState("saving");
    try {
      await saveDecision(jobId, verdict, reason);
      setState("saved");
    } catch {
      setState("editing");
      setError("Your decision was not saved. Check your connection and save again.");
    }
  }

  return (
    <section className={styles.decision} aria-labelledby="decision-title">
      <h2 id="decision-title">Your decision</h2>
      {jobId ? (
        <form onSubmit={submit}>
          <fieldset>
            <legend>What do you think, after looking at the evidence?</legend>
            {CHOICES.map(([value, label]) => (
              <label key={value} className={styles.choice}>
                <input type="radio" name="verdict" checked={verdict === value} onChange={() => { setVerdict(value); setState("editing"); }} />{label}
              </label>
            ))}
          </fieldset>
          <label className={styles.field}>Reason
            <textarea rows={3} maxLength={2000} value={reason} onChange={(event) => { setReason(event.target.value); setState("editing"); }} />
          </label>
          {error && <Notice tone="flag" alert>{error}</Notice>}
          {state === "saved" && <Notice>Decision saved. It is now in the PDF report.</Notice>}
          <div className={styles.actions}>
            <Button type="submit" disabled={state !== "editing"}>{state === "saving" ? "Saving" : "Save decision"}</Button>
            <ButtonLink kind="second" href={pdfUrl}>Download PDF report</ButtonLink>
          </div>
        </form>
      ) : (
        <>
          <p>With your own file, you record your decision here and it goes into the report.</p>
          <div className={styles.actions}><ButtonLink kind="second" href={pdfUrl}>Download sample PDF report</ButtonLink></div>
        </>
      )}
    </section>
  );
}
