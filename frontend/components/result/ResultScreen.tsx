"use client";

import { useMemo, useState } from "react";
import { Notice } from "@/components/base";
import { readResult } from "@/lib/result";
import type { Decision, IntelligenceResult } from "@/lib/types";
import CheckList from "./CheckList";
import DecisionForm from "./DecisionForm";
import PhotoViewer, { type View } from "./PhotoViewer";
import TechnicalDetails from "./TechnicalDetails";
import styles from "./result.module.css";

export default function ResultScreen({ result, mediaUrl, fileUrl, pdfUrl, jobId, decision, notRun = [] }: {
  result: IntelligenceResult;
  mediaUrl: string;
  fileUrl: (module: string, path: string) => string | null;
  pdfUrl: string;
  jobId: string | null;
  decision?: Decision | null;
  notRun?: string[];
}) {
  const shown = useMemo(() => readResult(result.module_results), [result]);
  const firstWithArea = shown.checks.find((check) => check.wording.tone !== "none" && check.areas.length)?.task ?? null;
  const [selected, setSelected] = useState<string | null>(firstWithArea);
  const [view, setView] = useState<View>(firstWithArea ? "areas" : "photo");

  // Boxes around people would cover the picture, so those appear only when that check is chosen.
  const areas = shown.checks.filter((check) => check.task !== "object_detection" || check.task === selected).flatMap((check) => check.areas);
  const maps = shown.maps.flatMap((map) => {
    const url = fileUrl(map.module, map.path);
    return url ? [{ label: map.label, url }] : [];
  });

  function showOnPhoto(task: string) {
    setSelected(task);
    setView("areas");
    const viewer = document.getElementById("viewer");
    if (viewer && viewer.getBoundingClientRect().top < 0) viewer.scrollIntoView();
  }
  function openCheck(task: string) {
    setSelected(task);
    document.getElementById(`check-${task}`)?.focus();
  }

  return (
    <div className={styles.result}>
      <div className={styles.media} id="viewer">
        {shown.kind === "video" ? <video className={styles.video} src={mediaUrl} controls aria-label="The video being checked" /> : <PhotoViewer src={mediaUrl} width={shown.width} height={shown.height} areas={areas} selected={selected} maps={maps}
          view={view} onView={setView} onSelect={openCheck} />}
      </div>
      <div className={styles.panel}>
        <h2 className={styles.headline}>{shown.headline}</h2>
        {notRun.length > 0 && <Notice tone="unsure">Some checks could not run: {notRun.join(", ")}. This result is not complete.</Notice>}
        <CheckList checks={shown.checks} selected={selected} showLabel="Show on photo" canShow={(check) => check.areas.length > 0} onShow={showOnPhoto} />
        <DecisionForm jobId={jobId} saved={decision} pdfUrl={pdfUrl} />
        <TechnicalDetails result={result} evidence={shown.evidence} fileUrl={fileUrl} />
      </div>
    </div>
  );
}
