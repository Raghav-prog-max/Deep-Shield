"use client";

import { useRef, useState, type PointerEvent } from "react";
import { Button } from "@/components/base";
import styles from "./review.module.css";

export type Zone = { zone_id: string; polygon: [number, number][] };
type Point = { x: number; y: number };
const SMALLEST = 0.03;

const toZone = (a: Point, b: Point): Zone => {
  const [x1, x2] = [Math.min(a.x, b.x), Math.max(a.x, b.x)], [y1, y2] = [Math.min(a.y, b.y), Math.max(a.y, b.y)];
  return { zone_id: "zone", polygon: [[x1, y1], [x2, y1], [x2, y2], [x1, y2]] };
};
// For people who do not use a mouse or finger.
const READY_MADE: [string, Zone][] = [
  ["Left half", toZone({ x: 0, y: 0 }, { x: 0.5, y: 1 })],
  ["Right half", toZone({ x: 0.5, y: 0 }, { x: 1, y: 1 })],
  ["Middle", toZone({ x: 0.25, y: 0.25 }, { x: 0.75, y: 0.75 })],
];

export default function ZonePicker({ videoUrl, zone, onChange }: { videoUrl: string; zone: Zone | null; onChange: (zone: Zone | null) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [start, setStart] = useState<Point | null>(null);

  const point = (event: PointerEvent): Point => {
    const area = box.current!.getBoundingClientRect();
    const inside = (value: number) => Math.round(Math.min(1, Math.max(0, value)) * 1000) / 1000;
    return { x: inside((event.clientX - area.left) / area.width), y: inside((event.clientY - area.top) / area.height) };
  };
  function finish(event: PointerEvent) {
    if (!start) return;
    const end = point(event);
    setStart(null);
    if (Math.abs(end.x - start.x) < SMALLEST || Math.abs(end.y - start.y) < SMALLEST) onChange(null);
  }

  const corners = zone && { left: zone.polygon[0][0], top: zone.polygon[0][1], right: zone.polygon[2][0], bottom: zone.polygon[2][1] };
  return (
    <div className={styles.zone}>
      <p><strong>Zone</strong> (optional). Drag on the picture to mark an area. The tool then looks for people who enter it, leave it or stay in it.</p>
      <div ref={box} className={styles.zoneFrame}
        onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); setStart(point(event)); }}
        onPointerMove={(event) => { if (start) onChange(toZone(start, point(event))); }}
        onPointerUp={finish} onPointerCancel={() => setStart(null)}>
        <video src={videoUrl} muted playsInline preload="metadata" aria-hidden="true" tabIndex={-1} />
        {corners && <span style={{ left: `${corners.left * 100}%`, top: `${corners.top * 100}%`, width: `${(corners.right - corners.left) * 100}%`, height: `${(corners.bottom - corners.top) * 100}%` }} />}
      </div>
      <div className={styles.row}>
        {READY_MADE.map(([label, ready]) => <Button key={label} kind="second" onClick={() => onChange(ready)}>{label}</Button>)}
        {zone && <Button kind="second" onClick={() => onChange(null)}>Remove zone</Button>}
      </div>
    </div>
  );
}
