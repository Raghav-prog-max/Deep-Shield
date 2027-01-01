import type { JobRecord } from "@/lib/types";

// Reports saved from real engine runs by scripts/build_examples.py. Nothing here is computed in the browser.
export type SavedExample = { id: string; title: string; truth: string; outcome: string };

export const SAVED_EXAMPLES: SavedExample[] = [
  { id: "edited-photo", title: "Edited photo", truth: "a real photo, with one area copied onto the table by us.",
    outcome: "it found the copied area, but it was wrong to call the photo AI-generated." },
  { id: "generated-face", title: "Generated face", truth: "a computer made this face. The person does not exist.",
    outcome: "it was right in both checks." },
  { id: "untouched-photo", title: "Untouched photo", truth: "a real photo of a cat, with no edits.",
    outcome: "it was wrong to call the photo AI-generated. This is why a person must decide." },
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
