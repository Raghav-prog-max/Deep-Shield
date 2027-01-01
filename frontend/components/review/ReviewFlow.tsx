"use client";

import { useEffect, useRef, useState } from "react";
import { Button, ButtonLink, Notice } from "@/components/base";
import ResultScreen from "@/components/result/ResultScreen";
import { ApiError, createAnalysisJob, evidenceUrl, fetchLimits, getJob, reportUrl, resolveApiBase, type UploadLimits } from "@/lib/api";
import type { JobRecord } from "@/lib/types";
import { checkLabel } from "@/lib/wording";
import Progress from "./Progress";
import UploadForm from "./UploadForm";
import type { Zone } from "./ZonePicker";
import styles from "./review.module.css";

const POLL_MS = 1000;
const LOST_AFTER = 20;          // failed polls in a row before we tell the person
const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function explain(reason: unknown): string {
  if (!(reason instanceof ApiError)) return "The connection was lost before the check finished. Check your internet and try again.";
  switch (reason.status) {
    case 404: return "This result has been deleted. Check the file again to get a new one.";
    case 413: return `${reason.message}. Try a smaller copy.`;
    case 415: return "The tool could not read this file. Save it again as JPEG, PNG or MP4, then try again.";
    case 429: return "You have checked many files in the last hour. Wait a while, then try again.";
    case 503: return "Many files are waiting right now. Try again in a few minutes.";
    default: return "The check did not start. Try again, or try another file.";
  }
}

export default function ReviewFlow() {
  const [server, setServer] = useState<"looking" | "on" | "off">("looking");
  const [limits, setLimits] = useState<UploadLimits | null>(null);
  const [media, setMedia] = useState<{ name: string; url: string } | null>(null);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState("");
  const run = useRef(0);        // goes up when a check starts or the page closes, so old loops stop

  async function connect() {
    setServer("looking");
    const { online } = await resolveApiBase();
    if (online) setLimits(await fetchLimits());
    setServer(online ? "on" : "off");
  }
  useEffect(() => {
    void connect();
    return () => { run.current += 1; };
  }, []);

  async function start(file: File, url: string, checks: string[], zones: Zone[]) {
    const mine = ++run.current;
    setError("");
    setJob(null);
    setMedia({ name: file.name, url });
    try {
      let latest = await createAnalysisJob(file, zones.length ? JSON.stringify(zones) : "", checks);
      let missed = 0;
      while (run.current === mine) {
        setJob(latest);
        if (latest.status !== "queued" && latest.status !== "running") return;
        await pause(POLL_MS);
        try {
          latest = await getJob(latest.job_id);
          missed = 0;
        } catch (reason) {
          if (reason instanceof ApiError && reason.status === 404 || ++missed >= LOST_AFTER) throw reason;
        }
      }
    } catch (reason) {
      if (run.current !== mine) return;
      setMedia(null);
      setError(explain(reason));
    }
  }

  function startOver() {
    run.current += 1;
    setMedia(null);
    setJob(null);
    setError("");
  }

  if (server !== "on") {
    return (
      <div className={styles.narrow}>
        <h1>Check a photo or video</h1>
        {server === "looking" ? <Notice>Connecting to the checker. This can take about a minute if it was asleep.</Notice> : (
          <>
            <Notice tone="unsure">Checking is not available right now. You can still open the sample case.</Notice>
            <div className={styles.row}><ButtonLink href="/sample/edited-photo">Open sample case</ButtonLink><Button kind="second" onClick={connect}>Try again</Button></div>
          </>
        )}
      </div>
    );
  }
  if (!media) {
    return <div className={styles.narrow}><h1>Check a {limits?.image_only ? "photo" : "photo or video"}</h1><UploadForm limits={limits} error={error} onStart={start} /></div>;
  }
  if (job?.result) {
    const notRun = (job.checks ?? []).filter((check) => check.status === "failed").map((check) => checkLabel(check.name));
    return (
      <>
        <div className={styles.resultHead}><h1>Result for {media.name}</h1><Button kind="second" onClick={startOver}>Check another file</Button></div>
        <ResultScreen result={job.result} mediaUrl={media.url} fileUrl={evidenceUrl} pdfUrl={reportUrl(job.job_id)} jobId={job.job_id} decision={job.decision} notRun={notRun} />
      </>
    );
  }
  if (job?.status === "failed") {
    return (
      <div className={styles.narrow}>
        <h1>This file could not be checked</h1>
        <Notice tone="flag" alert>The file may be damaged or use a format the tool cannot read. Save it again as JPEG, PNG or MP4, then try again.</Notice>
        <div className={styles.row}><Button onClick={startOver}>Choose another file</Button></div>
      </div>
    );
  }
  return <div className={styles.narrow}><Progress job={job} name={media.name} /></div>;
}
