"use client";

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/base";
import type { Area } from "@/lib/result";
import styles from "./result.module.css";

export type View = "photo" | "areas" | "map";
const MAX_ZOOM = 4;

export default function PhotoViewer({ src, width, height, areas, selected, maps, view, onView, onSelect }: {
  src: string;
  width: number;
  height: number;
  areas: Area[];
  selected: string | null;
  maps: { label: string; url: string }[];
  view: View;
  onView: (view: View) => void;
  onSelect: (task: string) => void;
}) {
  const [zoom, setZoom] = useState(1);
  const [split, setSplit] = useState(50);
  const [mapIndex, setMapIndex] = useState(0);
  const frame = useRef<HTMLDivElement>(null);
  const map = maps[mapIndex];

  // Bring the chosen area to the middle when the photo is larger than its frame.
  const target = areas.find((area) => area.task === selected);
  useEffect(() => {
    const box = frame.current;
    if (!box || !target || view !== "areas") return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    box.scrollTo({
      left: ((target.box.x + target.box.w / 2) / width) * box.scrollWidth - box.clientWidth / 2,
      top: ((target.box.y + target.box.h / 2) / height) * box.scrollHeight - box.clientHeight / 2,
      behavior: calm ? "auto" : "smooth",
    });
  }, [target, view, zoom, width, height]);

  const views: [View, string][] = [["photo", "Photo"]];
  if (areas.length) views.push(["areas", "Marked areas"]);
  if (maps.length) views.push(["map", "Edit map"]);

  return (
    <section className={styles.viewer} aria-label="Photo">
      <div className={styles.toolbar}>
        <div className={styles.group} role="group" aria-label="What to show">
          {views.map(([name, label]) => (
            <button type="button" key={name} aria-pressed={view === name} onClick={() => onView(name)}>{label}</button>
          ))}
        </div>
        <div className={styles.group} role="group" aria-label="Zoom">
          <button type="button" aria-label="Zoom out" disabled={zoom === 1} onClick={() => setZoom(zoom - 1)}>−</button>
          <button type="button" aria-label="Zoom in" disabled={zoom === MAX_ZOOM} onClick={() => setZoom(zoom + 1)}>+</button>
        </div>
      </div>

      <div className={styles.frame} ref={frame} tabIndex={zoom > 1 ? 0 : undefined} role="group" aria-label="Photo, scroll to move when zoomed in">
        <div className={styles.stage} style={{ aspectRatio: `${width} / ${height}`, width: `calc(min(100%, 70vh * ${width / height}) * ${zoom})` }}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={src} alt="The photo being checked" />
          {view === "map" && map && (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={map.url} alt={map.label} style={{ clipPath: `inset(0 0 0 ${split}%)` }} />
          )}
          {view === "map" && <span className={styles.splitLine} style={{ left: `${split}%` }} />}
          {view === "areas" && areas.map((area) => (
            <button type="button" key={area.id} className={styles.area} aria-pressed={area.task === selected}
              aria-label={`${area.label}. Open its result.`} onClick={() => onSelect(area.task)}
              style={{
                left: `${(area.box.x / width) * 100}%`, top: `${(area.box.y / height) * 100}%`,
                width: `${(area.box.w / width) * 100}%`, height: `${(area.box.h / height) * 100}%`,
              }}>
              <span>{area.label}</span>
            </button>
          ))}
        </div>
      </div>

      {view === "map" && (
        <div className={styles.compare}>
          <label>Drag to compare: photo on the left, map on the right
            <input type="range" min={0} max={100} value={split} onChange={(event) => setSplit(Number(event.target.value))} />
          </label>
          {maps.length > 1 && <Button kind="second" onClick={() => setMapIndex((mapIndex + 1) % maps.length)}>Show {maps[(mapIndex + 1) % maps.length].label.toLowerCase()}</Button>}
          <p>Look for a block that differs from everything around it. Edges and rough texture are often bright in normal photos.</p>
        </div>
      )}
    </section>
  );
}
