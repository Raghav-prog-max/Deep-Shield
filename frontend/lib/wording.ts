// The only place where API values become words. tests/test_ui_wording.py fails if the engines
// can return a value that has no line here.

export type Tone = "flag" | "unsure" | "none";
export type Wording = { tone: Tone; status: string; text: string };

const found = (text: string): Wording => ({ tone: "flag", status: "Found", text });
const nothing = (text: string): Wording => ({ tone: "none", status: "Nothing found", text });
const notRun = (text: string): Wording => ({ tone: "none", status: "Did not run", text });
const info = (status: string, text: string): Wording => ({ tone: "none", status, text });

export const RESULTS: Record<string, Wording> = {
  // Faces and AI images
  face_manipulation_indicated: found("The face looks altered."),
  ai_generation_indicated: found("There are signs of an AI-generated image."),
  inconclusive: { tone: "unsure", status: "Unclear", text: "The score is between the two limits." },
  no_face_manipulation_indicated: nothing("This does not prove the face is genuine."),
  no_ai_generation_indicated: nothing("This does not prove the photo is genuine."),
  not_applicable_no_face_detected: notRun("There is no face large enough to check."),
  not_run_no_face_detector: notRun("The face finder is not available on this server."),
  not_applicable_video_input: notRun("This check works on photos only."),

  // Edits
  copy_move_candidate: found("One area looks copied from another part of the picture."),
  copy_move_candidates_found: found("One area looks copied from another part of the picture."),
  no_copy_move_candidates: nothing("No copied area was found. Other kinds of edit are still possible."),
  exploratory_visualization: info("For you to look at", "This map has no automatic result."),
  observations: info("File details", "These details do not show whether the file was edited."),

  // People and objects
  detections_found: info("Seen", "The tool marked people or bags."),
  no_target_detections: nothing("No people or bags were seen."),
  person_detected: info("Seen", "A person."),
  backpack_detected: info("Seen", "A backpack."),
  handbag_detected: info("Seen", "A handbag."),
  suitcase_detected: info("Seen", "A suitcase."),

  // Events in a video
  candidates_found: found("There are moments to look at."),
  events_found: found("There are moments to look at."),
  no_candidates: nothing("No such moment was found."),
  no_event_candidates: nothing("No such moment was found."),
  zone_entry: found("A person entered the zone you drew."),
  zone_exit: found("A person left the zone you drew."),
  loitering_candidate: found("A person stayed in the zone for a long time."),
  crowding_candidate: found("Many people were close together."),
  running_candidate: found("A person moved fast."),
  unattended_object_candidate: found("A bag was left with no one near it."),
  kinematic_anomaly_candidate: found("A person moved in an unusual way."),
  normal_kinematic_trajectory: nothing("No unusual movement was found."),
  no_tracks_scored: notRun("No person was in view long enough to check."),
  zones_not_configured: notRun("Draw a zone on the video to use this check."),
  not_applicable_image: notRun("This check works on videos only."),
};

export function describeResult(value: string): Wording {
  if (Object.hasOwn(RESULTS, value)) return RESULTS[value];
  console.error(`No wording for API value "${value}"`);
  return info("Result not recognised", "Open the technical details to see what the tool returned.");
}

/** What each task checks, and the plain reasons it can be wrong. */
// The test results quoted below come from EVALUATION.md, reports/ and the engine limitations.
export const TASKS: Record<string, { name: string; wrongWhen: string }> = {
  face_manipulation: { name: "Altered face", wrongWhen: "the face is small, blurred or from a compressed video." },
  synthetic_image: { name: "AI-generated image", wrongWhen: "the photo is heavily edited, resized or unlike the photos the model learned from. Real photos are sometimes flagged." },
  copy_move: { name: "Copied area", wrongWhen: "the picture has repeated patterns, such as tiles, windows or leaves." },
  image_manipulation: { name: "Edit map", wrongWhen: "you read bright edges and texture as edits. They are often bright in normal photos." },
  ela_noise: { name: "Compression and noise map", wrongWhen: "you read bright edges and texture as edits. They are often bright in normal photos." },
  frequency_analysis: { name: "Fine pattern chart", wrongWhen: "you use it alone. In our test it did not tell real faces from generated ones." },
  jpeg_analysis: { name: "Earlier saves", wrongWhen: "the picture has large flat areas, such as sky or plain walls." },
  metadata: { name: "File details", wrongWhen: "the file came through a messaging app, which removes these details." },
  object_detection: { name: "People and bags", wrongWhen: "people overlap, or are small or partly hidden." },
  zone_entry: { name: "Entered a zone", wrongWhen: "the camera moves or the tool loses track of a person." },
  entry_exit: { name: "Entered or left a zone", wrongWhen: "the camera moves or the tool loses track of a person." },
  loitering: { name: "Stayed in a zone", wrongWhen: "the tool loses track of a person or mixes up two people." },
  unattended_object: { name: "Bag left alone", wrongWhen: "the owner is hidden behind someone or outside the picture." },
  crowding: { name: "Crowding", wrongWhen: "people overlap or the camera angle hides the distance between them." },
  running: { name: "Fast movement", wrongWhen: "the camera moves or a person is close to it." },
  temporal_gru: { name: "Unusual movement", wrongWhen: "the scene is ordinary CCTV. In our test it flagged 3 of 6 normal clips." },
};

export function describeTask(task: string) {
  if (Object.hasOwn(TASKS, task)) return TASKS[task];
  console.error(`No wording for API task "${task}"`);
  return { name: "Check not recognised", wrongWhen: "the web page is older than the server." };
}

/** The checks a person can choose. Names match GET /api/v1/intelligence/checks. */
export const CHECKS: { name: string; label: string; help: string; media: ("image" | "video")[]; optionalFor?: "video" }[] = [
  { name: "edits", label: "Copied areas and edit maps", help: "Looks for parts copied within the picture.", media: ["image", "video"] },
  { name: "faces", label: "Altered faces", help: "Looks for swapped or generated faces.", media: ["image", "video"] },
  { name: "ai_image", label: "AI-generated image", help: "Looks at the whole picture. Weak on video, so it is off there.", media: ["image", "video"], optionalFor: "video" },
  { name: "objects", label: "People and bags", help: "Marks people and bags.", media: ["image", "video"] },
  { name: "video_events", label: "Movement and events", help: "Looks for running, crowding and unusual movement.", media: ["video"] },
];

export const checkLabel = (name: string) => CHECKS.find((check) => check.name === name)?.label ?? "Check not recognised";
