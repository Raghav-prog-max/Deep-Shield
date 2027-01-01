import { describeResult, describeTask, type Wording } from "@/lib/wording";
import type { Box, Finding, ModuleResult } from "@/lib/types";

// Turns the API's results into what the result screen shows. It never computes or combines a score.

export type Area = { id: string; task: string; label: string; box: Box };
export type Evidence = { kind: string; label: string; module: string; path: string };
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
};

// These tasks only make pictures or file notes for a person to read, so they are not listed as checks.
const EVIDENCE_ONLY = ["image_manipulation", "ela_noise", "frequency_analysis", "jpeg_analysis", "metadata"];
const WRONG_MEDIA = ["not_applicable_image", "not_applicable_video_input"];
const ORDER = ["copy_move", "face_manipulation", "synthetic_image"];
// Pictures with the same shape as the photo, so they can be laid over it.
const MAPS: Record<string, string> = { ela_map: "Edit map", noise_map: "Noise map" };

/** Round down, so 0.9997 is never shown as 1.000, which reads as certainty. */
export const formatScore = (score: number) => (Math.floor(score * 1000) / 1000).toFixed(3);

export function readResult(modules: ModuleResult[]): ResultView {
  const rank = (task: string) => (ORDER.includes(task) ? ORDER.indexOf(task) : ORDER.length);
  const checks = modules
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
    .sort((a, b) => rank(a.task) - rank(b.task));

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
  return {
    kind: modules[0]?.media_type ?? "image",
    width: size?.width ?? 0,
    height: size?.height ?? 0,
    headline: headline(checks),
    checks,
    maps: all.filter((item) => MAPS[item.kind]).map((item) => ({ ...item, label: MAPS[item.kind] })),
    evidence: all,
  };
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
