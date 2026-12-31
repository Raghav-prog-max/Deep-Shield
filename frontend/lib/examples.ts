import type { JobRecord } from "@/lib/types";

// Reports saved from real engine runs by scripts/build_examples.py. Nothing here is computed in the browser.
export type SavedExample = { id: string; title: string; truth: string; outcome: string };

export const SAVED_EXAMPLES: SavedExample[] = [
  { id: "generated-face", title: "Computer-generated face", truth: "StyleGAN2 output. This person does not exist.",
    outcome: "Correct: flagged as a manipulated face and as AI-generated." },
  { id: "edited-photo", title: "Edited photo", truth: "A real photo. We copied one patch of it onto the table.",
    outcome: "Mixed: the copied patch was found, but the photo was also wrongly flagged as AI-generated." },
  { id: "untouched-photo", title: "Untouched photo", truth: "A real photo of a cat, with no edits.",
    outcome: "Wrong: flagged as AI-generated. This is why a person must review every result." },
];

const folder = (id: string) => `/examples/${id}`;

export const exampleImageUrl = (id: string) => `${folder(id)}/source.jpg`;
export const exampleReportUrl = (id: string) => `${folder(id)}/report.pdf`;

export function exampleEvidenceUrl(id: string, module: string, path: string): string {
  return `${folder(id)}/${module.slice(0, 3).toLowerCase()}/${path.split("/").pop()}`;
}

export async function loadExample(id: string): Promise<JobRecord> {
  const response = await fetch(`${folder(id)}/job.json`);
  if (!response.ok) throw new Error("This saved example could not be loaded.");
  return response.json() as Promise<JobRecord>;
}
