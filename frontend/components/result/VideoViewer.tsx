"use client";

import { useImperativeHandle, useRef, useState, type KeyboardEvent, type Ref } from "react";
import { Button, Notice } from "@/components/base";
import type { Moment } from "@/lib/result";
import styles from "./result.module.css";

/** Lets a result in the list open its first moment. */
export type VideoControl = { openFirst: (task: string) => void };

const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
const span = ({ start, end }: Moment) => (clock(start) === clock(end) ? `at ${clock(start)}` : `${clock(start)} to ${clock(end)}`);

export default function VideoViewer({ ref, src, duration, moments, fileUrl, onSelect }: {
  ref: Ref<VideoControl>;
  src: string;
  duration: number;
  moments: Moment[];
  fileUrl: (module: string, path: string) => string | null;
  onSelect: (task: string) => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const [chosen, setChosen] = useState<number | null>(null);
  const [time, setTime] = useState(0);
  const [cannotPlay, setCannotPlay] = useState(false);

  function open(index: number) {
    const moment = moments[index];
    if (!moment) return;
    setChosen(index);
    setTime(moment.start);
    if (video.current) video.current.currentTime = moment.start;
    onSelect(moment.task);
  }
  const next = () => open(chosen === null ? 0 : chosen + 1);
  const previous = () => { if (chosen !== null) open(chosen - 1); };
  useImperativeHandle(ref, () => ({ openFirst: (task) => open(moments.findIndex((moment) => moment.task === task)) }));

  // Only while the focus is in this part of the page, so the keys never get in the way of typing.
  function onKeyDown(event: KeyboardEvent) {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key.toLowerCase() === "n") next();
    if (event.key.toLowerCase() === "p") previous();
  }

  const moment = chosen === null ? null : moments[chosen];
  const frame = moment?.frame && fileUrl(moment.frame.module, moment.frame.path);
  const left = (seconds: number) => `${Math.min(100, (seconds / duration) * 100)}%`;
  return (
    <section className={styles.viewer} aria-label="Video" onKeyDown={onKeyDown}>
      <video ref={video} className={styles.video} src={src} controls playsInline hidden={cannotPlay} aria-label="The video being checked"
        onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)}
        onError={() => setCannotPlay(true)}
        onLoadedMetadata={(event) => setCannotPlay(event.currentTarget.videoWidth === 0)} />
      {cannotPlay && <Notice tone="unsure">Your browser cannot play this video format. You can still open each moment below and see its frame.</Notice>}

      {moments.length > 0 && duration > 0 && (
        <>
          <div className={styles.lanes} role="group" aria-label="Moments to look at">
            {[...new Set(moments.map((item) => item.task))].map((task) => (
              <div key={task} className={styles.lane}>
                <span>{moments.find((item) => item.task === task)?.name}</span>
                <div className={styles.track}>
                  {moments.map((item, index) => item.task === task && (
                    <button type="button" key={index} data-tone={item.wording.tone} aria-pressed={index === chosen} onClick={() => open(index)}
                      aria-label={`${item.name}, ${span(item)}`} title={span(item)}
                      style={{ left: `min(${left(item.start)}, calc(100% - 14px))`, width: left(item.end - item.start) }} />
                  ))}
                  <span className={styles.playhead} style={{ left: left(time) }} />
                </div>
              </div>
            ))}
            <p className={styles.times}><span>0:00</span><span>{clock(duration)}</span></p>
          </div>
          <div className={styles.actions}>
            <Button kind="second" disabled={!chosen} onClick={previous}>Previous moment</Button>
            <Button kind="second" disabled={chosen === moments.length - 1} onClick={next}>Next moment</Button>
          </div>
          <p className={styles.small}>Keyboard: N for next and P for previous, after you click or tab into this part.</p>
        </>
      )}
      <div aria-live="polite">
        {moment && (
          <div className={styles.moment}>
            <p><strong>{moment.name}</strong>, {span(moment)}</p>
            <p>{moment.wording.text}{moment.count > 1 && ` Seen ${moment.count} times in this stretch.`}</p>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            {frame && <img src={frame} alt={`Frame marked by the tool for: ${moment.name}`} />}
          </div>
        )}
      </div>
    </section>
  );
}
