import { describeResult, describeTask, type Wording } from "@/lib/wording";
import type { Box, Finding, ModuleResult } from "@/lib/types";

// Turns the API's results into what the result screen shows. It never computes or combines a score.

export type Area = { id: string; task: string; label: string; box: Box };
export type Evidence = { kind: string; label: string; module: string; path: string };
/** A stretch of a video worth looking at. Overlapping findings of one check become one moment. */
export type Moment = { task: string; name: string; start: number; end: number; count: number; wording: Wording; frame: { module: string; path: string } | null };
export type Check = {
  task: string;
  name: string;
  wording: Wording;
  wrongWhen: string;
  score: { value: number; low: number; high: number } | null;
  areas: Area[];
};
export type ResultView = {
  kind: "image" | "video";
  width: number;
  height: number;
  headline: string;
  checks: Check[];
  maps: Evidence[];
  evidence: Evidence[];
  moments: Moment[];
  duration: number;
};

// These tasks only make pictures or file notes for a person to read, so they are not listed as checks.
const EVIDENCE_ONLY = ["image_manipulation", "ela_noise", "frequency_analysis", "jpeg_analysis", "metadata"];
const WRONG_MEDIA = ["not_applicable_image", "not_applicable_video_input"];
const TONES = ["flag", "unsure", "none"];      // what needs a look comes first
const ORDER = ["copy_move", "face_manipulation", "synthetic_image"];
// Pictures with the same shape as the photo, so they can be laid over it.
const MAPS: Record<string, string> = { ela_map: "Edit map", noise_map: "Noise map" };

/** Round down, so 0.9997 is never shown as 1.000, which reads as certainty. */
export const formatScore = (score: number) => (Math.floor(score * 1000) / 1000).toFixed(3);

export function readResult(modules: ModuleResult[]): ResultView {
  const rank = (task: string) => (ORDER.includes(task) ? ORDER.indexOf(task) : ORDER.length);
  const checks = withoutRepeats(modules)
    .flatMap((module) => module.task_summaries
      .filter((summary) => !EVIDENCE_ONLY.includes(summary.task) && !WRONG_MEDIA.includes(summary.classification))
      .map((summary) => {
        const findings = module.findings.filter((finding) => finding.task === summary.task);
        const limits = findings.find((finding) => finding.thresholds?.high !== undefined)?.thresholds;
        const { name, wrongWhen } = describeTask(summary.task);
        return {
          task: summary.task, name, wrongWhen, wording: describeResult(summary.classification),
          score: summary.score !== null && limits?.low !== undefined && limits.high !== undefined
            ? { value: summary.score, low: limits.low, high: limits.high } : null,
          areas: module.media_type === "image" ? findings.flatMap(areasOf) : [],
        };
      }))
    .sort((a, b) => TONES.indexOf(a.wording.tone) - TONES.indexOf(b.wording.tone) || rank(a.task) - rank(b.task));

  const evidence = new Map<string, Evidence>();
  for (const finding of modules.flatMap((module) => module.findings)) {
    for (const item of finding.evidence) {
      evidence.set(`${finding.module}/${item.path}`, {
        kind: item.kind, label: item.description || item.kind.replaceAll("_", " "), module: finding.module, path: item.path,
      });
    }
  }
  const all = [...evidence.values()];
  const size = modules.find((module) => module.media_info.width)?.media_info;
  const kind = modules[0]?.media_type ?? "image";
  return {
    kind,
    width: size?.width ?? 0,
    height: size?.height ?? 0,
    headline: headline(checks),
    checks,
    maps: all.filter((item) => MAPS[item.kind]).map((item) => ({ ...item, label: MAPS[item.kind] })),
    evidence: all,
    moments: kind === "video" ? readMoments(modules) : [],
    duration: modules.find((module) => module.media_info.duration_s)?.media_info.duration_s ?? 0,
  };
}

/** Two engines look for zone events. Show the video-event engine's answer, unless only the other one found something. */
function withoutRepeats(modules: ModuleResult[]): ModuleResult[] {
  const events = modules.find((module) => module.module.startsWith("M03"));
  if (!events) return modules;
  const sameQuestion: Record<string, string> = { zone_entry: "entry_exit", loitering: "loitering" };
  const isFound = (value: string) => describeResult(value).tone === "flag";
  return modules.map((module) => !module.module.startsWith("M01") ? module : {
    ...module,
    task_summaries: module.task_summaries.filter((summary) => {
      const other = events.task_summaries.find((item) => item.task === sameQuestion[summary.task]);
      return !other || (isFound(summary.classification) && !isFound(other.classification));
    }),
  });
}

function readMoments(modules: ModuleResult[]): Moment[] {
  const single = withoutRepeats(modules).flatMap((module) => {
    const shown = new Set(module.task_summaries.map((summary) => summary.task));
    return module.findings.filter((finding) => shown.has(finding.task)).flatMap((finding): Moment[] => {
      const wording = describeResult(finding.classification);
      if (wording.tone === "none") return [];
      const spans = finding.temporal?.segments_above_high.map((part) => [part.start_s, part.end_s])
        ?? [[finding.time_start_s ?? finding.timestamp_s, finding.time_end_s ?? finding.timestamp_s]];
      const picture = finding.evidence.find((item) => /\.(jpe?g|png)$/i.test(item.path));
      return spans.flatMap(([start, end]) => start === null || end === null ? [] : [{
        task: finding.task, name: describeTask(finding.task).name, start, end, count: 1, wording,
        frame: picture ? { module: finding.module, path: picture.path } : null,
      }]);
    });
  }).sort((a, b) => a.start - b.start);

  const merged: Moment[] = [];
  for (const moment of single) {
    const open = merged.find((item) => item.task === moment.task && item.wording.text === moment.wording.text && moment.start <= item.end);
    if (open) {
      open.end = Math.max(open.end, moment.end);
      open.count += 1;
    } else merged.push({ ...moment });
  }
  return merged;
}

function areasOf(finding: Finding): Area[] {
  const area = (suffix: string, label: string, box: Box) => ({ id: finding.finding_id + suffix, task: finding.task, label, box });
  if (finding.task === "copy_move") {
    const pair = [finding.explanation?.source_bbox, finding.explanation?.target_bbox];
    return pair.flatMap((value, i) => {
      if (!Array.isArray(value)) return [];
      const [x, y, w, h] = value as number[];
      return [area(`-${i}`, `Matching area ${i + 1}`, { x, y, w, h })];
    });
  }
  return finding.region ? [area("", finding.task === "face_manipulation" ? "Face" : describeResult(finding.classification).text.replace(/^An? |\.$/g, ""), finding.region)] : [];
}

const inSentence = (names: string[]) => {
  const lower = names.map((name) => (name.startsWith("AI") ? name : name.charAt(0).toLowerCase() + name.slice(1)));
  return lower.length < 2 ? lower.join("") : `${lower.slice(0, -1).join(", ")} and ${lower.at(-1)}`;
};

/** One sentence that repeats the separate results. It is not an overall score. */
function headline(checks: Check[]): string {
  const named = (tone: Wording["tone"]) => checks.filter((check) => check.wording.tone === tone).map((check) => check.name);
  const flagged = named("flag"), unclear = named("unsure");
  if (flagged.length) return `Found something in ${flagged.length === 1 ? "one check" : `${flagged.length} checks`}: ${inSentence(flagged)}.`;
  if (unclear.length) return `Nothing definite. Still unclear: ${inSentence(unclear)}.`;
  return "No check found signs of editing. This does not prove the file is genuine.";
}
