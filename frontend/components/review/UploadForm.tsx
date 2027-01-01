"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { Button, Details, Notice } from "@/components/base";
import type { UploadLimits } from "@/lib/api";
import { CHECKS } from "@/lib/wording";
import ZonePicker, { type Zone } from "./ZonePicker";
import styles from "./review.module.css";

const IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"];
const VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm", "m4v"];
const extension = (name: string) => name.split(".").pop()?.toLowerCase() ?? "";
export const isVideo = (file: File) => VIDEO_TYPES.includes(extension(file.name));
const inMb = (bytes: number) => (bytes < 100_000 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`);

/** What is wrong with the file and how to fix it, or "" when it can be checked. */
function problemWith(file: File, limits: UploadLimits | null): string {
  const video = isVideo(file);
  if (!video && !IMAGE_TYPES.includes(extension(file.name))) {
    return `"${file.name}" is not a type this tool can read. Save it as JPEG or PNG${limits?.image_only ? "" : ", or as MP4 for a video"}, then try again.`;
  }
  if (video && limits?.image_only) return "This server checks photos only. Take a screenshot of the moment you want to check and use that.";
  if (!file.size) return "This file is empty. Choose another one.";
  if (limits && file.size > limits.max_upload_mb * 1024 * 1024) {
    return `This file is ${inMb(file.size)}. The limit is ${limits.max_upload_mb} MB. Try a ${video ? "shorter clip" : "smaller copy of the photo"}.`;
  }
  return "";
}

export default function UploadForm({ limits, error, onStart }: {
  limits: UploadLimits | null;
  error: string;
  onStart: (file: File, previewUrl: string, checks: string[], zones: Zone[]) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [problem, setProblem] = useState("");
  const [off, setOff] = useState<string[]>([]);
  const [zone, setZone] = useState<Zone | null>(null);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const kind = file && isVideo(file) ? "video" : "image";
  const available = CHECKS.filter((check) => check.media.includes(kind));
  const chosen = available.filter((check) => !off.includes(check.name)).map((check) => check.name);

  const choose = (next: File | undefined) => {
    if (!next) return;
    const found = problemWith(next, limits);
    setProblem(found);
    setZone(null);
    setFile(found ? null : next);
    setUrl(found ? "" : URL.createObjectURL(next));
    setOff(CHECKS.filter((check) => isVideo(next) && check.optionalFor === "video").map((check) => check.name));
  };

  useEffect(() => {
    const paste = (event: ClipboardEvent) => { if (event.clipboardData?.files.length) choose(event.clipboardData.files[0]); };
    document.addEventListener("paste", paste);
    return () => document.removeEventListener("paste", paste);
  });

  function submit(event: FormEvent) {
    event.preventDefault();
    if (file && chosen.length) onStart(file, url, chosen, zone ? [zone] : []);
  }

  const types = limits?.image_only ? IMAGE_TYPES : [...IMAGE_TYPES, ...VIDEO_TYPES];
  return (
    <form className={styles.upload} onSubmit={submit}>
      <div className={`${styles.drop} ${over ? styles.over : ""}`}
        onDragOver={(event) => { event.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(event) => { event.preventDefault(); setOver(false); choose(event.dataTransfer.files[0]); }}>
        {file && kind === "image" && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={url} alt="Preview of your photo" />
        )}
        {file && kind === "video" && <video src={url} controls muted aria-label="Preview of your video" />}
        <p>{file ? <><strong>{file.name}</strong>, {inMb(file.size)}</> : `Drop a ${limits?.image_only ? "photo" : "photo or video"} here, paste it, or choose a file.`}</p>
        <label className={styles.visuallyHidden}>Photo or video to check
          <input ref={input} type="file" tabIndex={-1} accept={types.map((type) => `.${type}`).join(",")}
            onChange={(event) => { choose(event.target.files?.[0]); event.target.value = ""; }} />
        </label>
        <Button kind={file ? "second" : "main"} onClick={() => input.current?.click()}>{file ? "Choose another file" : "Choose a file"}</Button>
      </div>
      {(problem || error) && <Notice tone="flag" alert>{problem || error}</Notice>}
      {file && (
        <>
          <Button type="submit" disabled={!chosen.length}>Check this {kind === "video" ? "video" : "photo"}</Button>
          <Details title="More options">
            <fieldset className={styles.options}>
              <legend>Checks to run</legend>
              {available.map((check) => (
                <label key={check.name}>
                  <input type="checkbox" checked={!off.includes(check.name)}
                    onChange={() => setOff(off.includes(check.name) ? off.filter((name) => name !== check.name) : [...off, check.name])} />
                  <span>{check.label}<small>{check.help}</small></span>
                </label>
              ))}
            </fieldset>
            {!chosen.length && <p>Choose at least one check.</p>}
            {kind === "video" && <ZonePicker videoUrl={url} zone={zone} onChange={setZone} />}
          </Details>
        </>
      )}
      <p className={styles.soft}>
        {limits && `Up to ${limits.max_upload_mb} MB. `}
        {limits && limits.retention_hours > 0 && `Your file is deleted after the check, and the result about ${limits.retention_hours} ${limits.retention_hours === 1 ? "hour" : "hours"} later.`}
      </p>
    </form>
  );
}
