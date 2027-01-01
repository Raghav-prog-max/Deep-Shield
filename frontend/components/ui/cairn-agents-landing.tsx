"use client"

// The Deep Shield landing page, in one file. Each section opens onto a landscape photo, and product cards sit on it.
// GSAP and ScrollTrigger drive the scrolling: the hero window grows, and the workflow panel pins and steps through.
// All text is in the "content" region. The sample results there match frontend/public/examples and the test
// numbers match scripts/check_reported_metrics.py; tests/test_landing_claims.py fails if they drift apart.
import * as React from "react"
import { gsap } from "gsap"
import { ScrollTrigger } from "gsap/ScrollTrigger"

const logoUrl = "/logo.png"

if (typeof window !== "undefined") gsap.registerPlugin(ScrollTrigger)

export type CnlLink = { label: string; href?: string }

export type CnlScenario = {
  /** The chip under the window, e.g. "Outage". */
  label: string
  /** The dark bubble: what just happened to the business. */
  alert: string
  /** The white bubble: the agent's answer. */
  reply: string
  replyLink?: CnlLink | null
  /** The voice pill: a caller's line, heard live. */
  voice: string
}

export type CnlLogoStyle = "script" | "badge" | "heavy" | "round" | "mono" | "serif"

export type CnlLogo = { name: string; style?: CnlLogoStyle; color?: string; src?: string }

export type CnlPanel = "add" | "checks" | "results" | "decide"

export type CnlRow = { title: string; text: string }

export type CnlStep = { title: string; text: string; panel: CnlPanel }

export type CnlCanvas = {
  kicker?: string
  heading?: string
  title: string
  text: string
  steps: CnlStep[]
  /** The checks a person can choose. */
  checks: CnlRow[]
  /** Measured on held-out test files. "weak" marks results a person should not lean on. */
  measured: { name: string; text: string; result: string; weak?: boolean }[]
  decisions: CnlRow[]
}

export type CnlSampleCase = {
  photo: string
  width: number
  height: number
  title: string
  truth: string
  areas: { label: string; x: number; y: number; w: number; h: number }[]
  results: { name: string; status: string; text: string; found?: boolean }[]
  href: string
}

export type CnlStat = {
  value: number
  /** Counts from here, e.g. an industry hold time down to zero. */
  from?: number
  decimals?: number
  prefix?: string
  suffix?: string
  label: string
  note?: string
}

export type CnlImages = { hero?: string; canvas?: string; call?: string; cta?: string }

export type CnlPaletteName = "fog" | "ember"

export type CnlPalette = {
  /** Page colour, light. */
  bg: string
  /** Page colour, dark. */
  night: string
  /** The ember dot: alerts, kickers, the active step number. */
  accent: string
  /** The agent's colour: its dot, links, focus rings. */
  agent: string
  /** Fallback art behind every photo: sky top, sky bottom, four ridges near to far. */
  ridges: string[]
}

export type CnlPaletteInput = { bg?: string; night?: string; accent?: string; agent?: string; ridges?: string[] }

export interface CairnAgentsLandingProps {
  brand?: string
  /** Replaces the cairn mark. */
  logo?: React.ReactNode
  nav?: CnlLink[]
  login?: CnlLink | null
  /** The nav's pill. */
  action?: CnlLink
  /** The pill above the headline. */
  announcement?: CnlLink | null
  /** "\n" breaks the line. Pass it in braces so the newline is real. */
  title?: string
  subtitle?: string
  /** The hero button. */
  primaryAction?: CnlLink
  scenarios?: CnlScenario[]
  /** The note in the corner of the hero window. */
  heroNote?: string
  logosLabel?: string
  logos?: CnlLogo[] | null
  canvas?: CnlCanvas | null
  sample?: { kicker?: string; title: string; text?: string; data: CnlSampleCase } | null
  stats?: { kicker?: string; title?: string; items: CnlStat[] } | null
  cta?: { kicker?: string; title: string; text?: string; action?: string; assurances?: string[] } | null
  footer?: { tagline?: string; columns?: { title: string; links: CnlLink[] }[]; note?: string } | null
  images?: CnlImages
  palette?: CnlPaletteName | CnlPaletteInput
  /** "auto" follows a `.dark` class on an ancestor. */
  scheme?: "auto" | "light" | "dark"
  /** Called when the user toggles theme. */
  onSchemeChange?: (scheme: "light" | "dark") => void
  /** Sets the hero window's scale. A definite length; defaults to 100svh. */
  height?: string
  className?: string
  style?: React.CSSProperties
}


// #region content
const U = (id: string, w: number) => "https://images.unsplash.com/photo-" + id + "?auto=format&fit=crop&q=72&w=" + w

const DEFAULT_IMAGES = {
  hero: U("1500534314209-a25ddb2bd429", 2400),
  canvas: U("1469474968028-56623f02e42e", 2000),
  call: U("1506905925346-21bda4d32df4", 2200),
  cta: U("1519681393784-d120267933ba", 2400),
}

const PALETTES = {
  fog: {
    bg: "#f7f7f5",
    night: "#0c0d0d",
    accent: "#e4572e",
    agent: "#2a6ee0",
    ridges: ["#c9d3dc", "#e7d9cc", "#a9b8b4", "#86998f", "#5f776c", "#3c5148"],
  },
  ember: {
    bg: "#f8f5f0",
    night: "#100d0b",
    accent: "#d9480f",
    agent: "#0f7c6e",
    ridges: ["#f2c8a0", "#f6e2c8", "#d59b86", "#b9767a", "#8a5868", "#4f3646"],
  },
}

const DEFAULT_NAV = [
  { label: "How it works", href: "#product" },
  { label: "Sample result", href: "#demo" },
  { label: "Check a file", href: "#workspace" },
]

// What the tool really returned for the three saved sample cases.
const DEFAULT_SCENARIOS = [
  {
    label: "Edited photo",
    alert: "Sample: a real photo. We copied one area of it onto the table.",
    reply: "Two areas of this photo match each other. The AI-image check also flagged the photo, and that was wrong.",
    replyLink: { label: "Open this sample", href: "/sample/edited-photo" },
    voice: "The tool cannot tell which area is the original.",
  },
  {
    label: "Generated face",
    alert: "Sample: a computer made this face.",
    reply: "The face check and the AI-image check both found signs. Both were right.",
    replyLink: { label: "Open this sample", href: "/sample/generated-face" },
    voice: "Two checks, two separate results.",
  },
  {
    label: "Untouched photo",
    alert: "Sample: a real photo of a cat, with no edits.",
    reply: "The AI-image check flagged this photo. That was wrong.",
    replyLink: { label: "Open this sample", href: "/sample/untouched-photo" },
    voice: "This is why a person must decide.",
  },
]

const DEFAULT_LOGOS = [
  { name: "Copied areas", style: "script", color: "#b8321f" },
  { name: "Altered faces", style: "badge", color: "#ef5b25" },
  { name: "AI images", style: "heavy", color: "#151515" },
  { name: "People and bags", style: "round", color: "#6b2bd9" },
  { name: "Movement", style: "mono", color: "#0f5f8a" },
  { name: "You decide", style: "serif", color: "#2f5d3a" },
]

const DEFAULT_CANVAS = {
  kicker: "How it works",
  heading: "Evidence for\ncareful decisions",
  title: "From file to report",
  text: "Add a file, choose the checks, look at the evidence, then record your own decision.",
  steps: [
    { title: "Add a file", panel: "add", text: "Drop, paste or choose a photo or video. You see its preview, name and size before anything starts." },
    { title: "Choose the checks", panel: "checks", text: "The right checks are already on. You can turn any of them off, and mark a zone on a video." },
    { title: "Look at the evidence", panel: "results", text: "Each check shows its own result and when it can be wrong. These are its test results, including the weak ones." },
    { title: "Decide and report", panel: "decide", text: "You choose the answer and write the reason. Both go into the PDF report." },
  ],
  checks: [
    { title: "Copied areas and edit maps", text: "Looks for parts copied within the picture." },
    { title: "Altered faces", text: "Looks for swapped or generated faces." },
    { title: "AI-generated image", text: "Looks at the whole picture. Off for video." },
    { title: "People and bags", text: "Marks people and bags." },
    { title: "Movement and events", text: "Video only: running, crowding, unusual movement." },
  ],
  // python scripts/check_reported_metrics.py
  measured: [
    { name: "AI images", text: "240 pictures", result: "204 of 218 right" },
    { name: "Faces in photos", text: "651 faces", result: "349 of 364 right" },
    { name: "Faces in video", text: "315 faces", result: "67 of 84 right", weak: true },
    { name: "Whole videos", text: "40 videos", result: "8 of 10 right", weak: true },
    { name: "Movement", text: "6 normal clips", result: "3 wrongly flagged", weak: true },
  ],
  decisions: [
    { title: "Edited", text: "You think the file was changed." },
    { title: "Not edited", text: "You think the file was not changed." },
    { title: "Needs more checks", text: "You cannot tell yet." },
  ],
}

const DEFAULT_SAMPLE = {
  kicker: "Sample result",
  title: "One photo,\nseparate results.",
  text: "This is a saved result from a real check. One check was right about this photo and one was wrong, and we show both.",
  data: {
    photo: "/examples/edited-photo/source.jpg",
    width: 600,
    height: 400,
    title: "Edited photo",
    truth: "A real photo, with one area copied onto the table by us",
    areas: [
      { label: "Matching area 1", x: 36, y: 262, w: 140, h: 118 },
      { label: "Matching area 2", x: 247, y: 142, w: 140, h: 118 },
    ],
    results: [
      { name: "Copied area", status: "Found", text: "Right. Two areas match.", found: true },
      { name: "AI-generated image", status: "Found", text: "Wrong. This is a real photo.", found: true },
      { name: "Altered face", status: "Did not run", text: "There is no face in the photo." },
    ],
    href: "/sample/edited-photo",
  },
}

const DEFAULT_STATS = {
  kicker: "No single score",
  title: "You see each result on its own.",
  items: [
    { value: 4, label: "Analysis engines", note: "Each gives its own results" },
    { value: 0, label: "Overall scores", note: "Results are never combined" },
    { value: 3, label: "Answers to choose from", note: "Edited, not edited, more checks" },
    { value: 1, label: "Person who decides", note: "You, not the tool" },
  ],
}

const DEFAULT_CTA = {
  kicker: "Try it",
  title: "Make the evidence\nvisible.",
  text: "Check your own photo or video, or open a finished sample case first.",
  assurances: ["No overall score", "Weak results shown too", "Your file is deleted after the check"],
}

const DEFAULT_FOOTER = {
  tagline: "See what was changed in a photo, and where. The tool can be wrong, so a person decides.",
  columns: [
    {
      title: "Use it",
      links: [
        { label: "Check a file", href: "/review" },
        { label: "How it works", href: "#product" },
      ],
    },
    {
      title: "Sample cases",
      links: [
        { label: "Edited photo", href: "/sample/edited-photo" },
        { label: "Generated face", href: "/sample/generated-face" },
        { label: "Untouched photo", href: "/sample/untouched-photo" },
      ],
    },
    {
      title: "Project",
      links: [{ label: "Source code", href: "https://github.com/Raghav-prog-max/Deep-Shield" }],
    },
  ],
  note: "Results can be wrong. A person decides.",
}
// #endregion content

// #region logic
function clamp(v: number, a: number, b: number) {
  return Math.min(b, Math.max(a, v))
}

function formatStat(v: number, decimals: number) {
  return v.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
}

function splitTitle(t: string) {
  return t.split("\n").map((s) => s.trim()).filter(Boolean)
}

function splitWords(t: string) {
  return t.split(/\s+/).filter(Boolean)
}

function nextIndex(i: number, key: string, n: number) {
  if (key === "ArrowRight" || key === "ArrowDown") return (i + 1) % n
  if (key === "ArrowLeft" || key === "ArrowUp") return (i - 1 + n) % n
  if (key === "Home") return 0
  if (key === "End") return n - 1
  return i
}

/** Which of n steps a pinned scroll progress (0–1) is on. */
function stepAt(p: number, n: number) {
  return clamp(Math.floor(clamp(p, 0, 1) * n), 0, n - 1)
}

/** How far through step i that progress is (0–1). */
function stepLocal(p: number, n: number, i: number) {
  return clamp(p * n - i, 0, 1)
}

function mulberry32(seed: number) {
  let a = seed | 0
  return function () {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** When each transcript line is spoken, from its length. */
function ridgePath(seed: number, base: number, amp: number, w = 1600, h = 900) {
  const rnd = mulberry32(seed)
  const ph = rnd() * 6.283
  const n = 40
  let d = "M0 " + h
  for (let i = 0; i <= n; i++) {
    const x = (i / n) * w
    const y = base - amp * (0.55 * Math.sin(i * 0.33 + ph) + 0.3 * Math.sin(i * 0.91 + ph * 2) + 0.15 * (rnd() * 2 - 1))
    d += " L" + x.toFixed(1) + " " + y.toFixed(1)
  }
  return d + " L" + w + " " + h + " Z"
}

function resolvePalette(p?: CnlPaletteName | CnlPaletteInput) {
  const base: CnlPalette = PALETTES.fog
  if (!p) return base
  if (typeof p === "string") return (p === "ember" ? PALETTES.ember : base) as CnlPalette
  return {
    bg: p.bg || base.bg,
    night: p.night || base.night,
    accent: p.accent || base.accent,
    agent: p.agent || base.agent,
    ridges: p.ridges && p.ridges.length >= 6 ? p.ridges.slice(0, 6) : base.ridges,
  }
}
// #endregion logic

const CNL_CSS = `
.cnl-root{--cnl-bg:var(--cnl-day,#f7f7f5);--cnl-ink:#111211;--cnl-mute:#5c5f5b;--cnl-faint:#878a86;--cnl-line:rgba(17,18,17,.1);--cnl-soft:#ebebe8;--cnl-card:#fff;--cnl-card-ink:#151615;--cnl-card-mute:#686b67;--cnl-card-line:rgba(0,0,0,.08);--cnl-card-soft:#f1f1ef;--cnl-dark:#0b0b0c;--cnl-serif:"Instrument Serif","Newsreader","Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;--cnl-sans:"Inter","Inter Variable",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;--cnl-mono:"JetBrains Mono","SF Mono",ui-monospace,Menlo,Consolas,monospace;--cnl-in:24px;--cnl-r:14px;--cnl-sp:1;--cnl-ease:cubic-bezier(.22,1,.36,1);position:relative;background:var(--cnl-bg);color:var(--cnl-ink);font-family:var(--cnl-sans);font-size:15px;line-height:1.5;overflow-x:clip;-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;isolation:isolate}
.cnl-root[data-scheme=dark],:where(.dark) .cnl-root[data-scheme=auto]{--cnl-bg:var(--cnl-night-bg,#0c0d0d);--cnl-ink:#efeeea;--cnl-mute:#a5a7a2;--cnl-faint:#7d807b;--cnl-line:rgba(255,255,255,.1);--cnl-soft:#1d1f1e;--cnl-card:#151716;--cnl-card-ink:#f0efeb;--cnl-card-mute:#a3a5a0;--cnl-card-line:rgba(255,255,255,.08);--cnl-card-soft:#202221;color-scheme:dark}
.cnl-root :where(*,*::before,*::after){box-sizing:border-box}
.cnl-root :where(h1,h2,h3,p,ol,ul,figure,blockquote){margin:0;padding:0}
.cnl-root :where(ol,ul){list-style:none}
.cnl-root :where(a){color:inherit;text-decoration:none}
.cnl-root :where(button){font:inherit;color:inherit;background:none;border:0;padding:0;margin:0;cursor:pointer;text-align:inherit}
.cnl-root :where(input,select,textarea){font:inherit;color:inherit}
.cnl-root :where(a,button,input,textarea,label,[tabindex]):focus-visible{outline:2px solid var(--cnl-agent);outline-offset:3px;border-radius:8px}
.cnl-root [data-sec]{scroll-margin-top:72px}
.cnl-svg{display:block;max-width:none;flex:none}
.cnl-kicker{display:inline-flex;align-items:center;gap:10px;font:500 10.5px/1 var(--cnl-mono);letter-spacing:.1em;text-transform:uppercase;color:var(--cnl-ink)}
.cnl-kicker::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--cnl-accent);box-shadow:0 0 0 4px color-mix(in oklab,var(--cnl-accent) 18%,transparent)}

.cnl-nav{position:sticky;top:0;z-index:40;height:68px;display:flex;align-items:center;gap:20px;padding:0 28px;transition:background-color .35s,box-shadow .35s,transform .5s var(--cnl-ease)}
.cnl-nav.is-scrolled{background:color-mix(in oklab,var(--cnl-bg) 84%,transparent);-webkit-backdrop-filter:blur(14px) saturate(1.3);backdrop-filter:blur(14px) saturate(1.3);box-shadow:0 1px 0 var(--cnl-line)}
.cnl-nav.is-hidden{transform:translateY(-102%)}
.cnl-brand{display:inline-flex;align-items:center;gap:9px;font-size:19px;font-weight:600;letter-spacing:-.03em;min-width:140px}
.cnl-brand .cnl-svg{transition:transform .6s var(--cnl-ease)}
.cnl-brand:hover .cnl-svg{transform:rotate(-8deg) translateY(-1px)}
.cnl-links{position:relative;display:flex;align-items:center;gap:2px;margin-left:44px;margin-right:auto}
.cnl-links::before{content:"";position:absolute;top:0;left:0;height:34px;width:var(--cnl-lw,0px);transform:translateX(var(--cnl-lx,0px));border-radius:999px;background:var(--cnl-soft);opacity:var(--cnl-lo,0);transition:transform .4s var(--cnl-ease),width .4s var(--cnl-ease),opacity .25s}
.cnl-link{position:relative;height:34px;display:inline-flex;align-items:center;padding:0 14px;font-size:13.5px;color:var(--cnl-mute);border-radius:999px;transition:color .2s}
.cnl-link:hover{color:var(--cnl-ink)}
.cnl-nav-end{display:flex;align-items:center;gap:22px}
.cnl-signin{font-size:13.5px;color:var(--cnl-mute);transition:color .2s}
.cnl-signin:hover{color:var(--cnl-ink)}
.cnl-burger{display:none;width:38px;height:38px;border-radius:999px;align-items:center;justify-content:center;background:var(--cnl-soft)}
.cnl-sheet{position:fixed;inset:0;z-index:60;background:var(--cnl-bg);display:flex;flex-direction:column;padding:16px 20px 28px;animation:cnl-fade .35s var(--cnl-ease)}
.cnl-sheet-top{display:flex;align-items:center;justify-content:space-between;height:44px}
.cnl-sheet-links{display:flex;flex-direction:column;gap:4px;margin-top:40px}
.cnl-sheet-links a,.cnl-sheet-links button{font-family:var(--cnl-serif);font-size:44px;line-height:1.15;letter-spacing:-.02em;animation:cnl-rise .6s var(--cnl-ease) both}
.cnl-sheet-end{margin-top:auto;display:flex;gap:12px;align-items:center;flex-wrap:wrap}

.cnl-theme-toggle{display:inline-flex;align-items:center;justify-content:center;gap:7px;height:34px;padding:0 12px;border-radius:999px;border:1px solid var(--cnl-line);background:var(--cnl-card);color:var(--cnl-ink);font-size:13px;font-weight:500;cursor:pointer;transition:background-color .25s,border-color .25s,color .25s,transform .2s var(--cnl-ease),box-shadow .25s;box-shadow:0 1px 2px rgba(0,0,0,.04);user-select:none;flex-shrink:0}
.cnl-theme-toggle:hover{background:var(--cnl-soft);border-color:color-mix(in oklab,var(--cnl-ink) 25%,transparent);transform:translateY(-1px)}
.cnl-theme-toggle:active{transform:translateY(0)}
.cnl-theme-toggle .cnl-svg{transition:transform .4s var(--cnl-ease)}
.cnl-theme-toggle:hover .cnl-svg{transform:rotate(18deg)}
.cnl-theme-toggle.is-sheet{height:44px;padding:0 18px;font-size:14px;background:var(--cnl-soft);border-color:transparent;box-shadow:none}
.cnl-root,.cnl-nav,.cnl-app,.cnl-card,.cnl-mem,.cnl-sheet,.cnl-dialog-box,.cnl-foot,.cnl-foot-bottom,.cnl-stat,.cnl-person,.cnl-theme-toggle,.cnl-pill{transition:background-color .3s ease,border-color .3s ease,color .3s ease}

.cnl-pill{--cnl-mx:0px;--cnl-my:0px;position:relative;display:inline-flex;align-items:center;justify-content:center;gap:8px;height:34px;padding:0 16px;border-radius:999px;background:var(--cnl-ink);color:var(--cnl-bg);font-size:13.5px;font-weight:500;white-space:nowrap;overflow:hidden;transition:background-color .25s,box-shadow .3s;box-shadow:0 1px 0 rgba(255,255,255,.12) inset,0 6px 18px -8px rgba(0,0,0,.45)}
.cnl-pill.is-lg{height:44px;padding:0 22px;font-size:14.5px}
.cnl-pill.is-light{background:#fff;color:#111}
.cnl-pill:disabled{opacity:.45;cursor:not-allowed}
.cnl-roll{position:relative;display:inline-block;overflow:hidden;height:1.3em;line-height:1.3em}
.cnl-roll>span{display:block;transition:transform .5s var(--cnl-ease)}
.cnl-roll::after{content:attr(data-t);position:absolute;left:0;top:100%;transition:transform .5s var(--cnl-ease)}
.cnl-pill:hover .cnl-roll>span,.cnl-pill:hover .cnl-roll::after{transform:translateY(-100%)}

.cnl-hero{padding:40px 0 0}
.cnl-hero-copy{display:flex;flex-direction:column;align-items:center;text-align:center;padding:0 20px}
.cnl-badge{display:inline-flex;align-items:center;gap:10px;height:28px;padding:0 9px 0 12px;border-radius:999px;background:var(--cnl-soft);font:500 10.5px/1 var(--cnl-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--cnl-ink);margin-bottom:22px;transition:background-color .25s}
.cnl-badge:hover{background:color-mix(in oklab,var(--cnl-soft) 70%,var(--cnl-ink) 8%)}
.cnl-badge .cnl-svg{transition:transform .35s var(--cnl-ease);opacity:.6}
.cnl-badge:hover .cnl-svg{transform:translateX(3px)}
.cnl-badge-dot{position:relative;width:7px;height:7px;border-radius:50%;background:var(--cnl-ink)}
.cnl-badge-dot::after{content:"";position:absolute;inset:-4px;border-radius:50%;border:1px solid var(--cnl-ink);opacity:0;animation:cnl-ping 2.6s var(--cnl-ease) infinite}
.cnl-title{font-family:var(--cnl-serif);font-weight:400;font-size:clamp(46px,7.4vw,78px);line-height:1.02;letter-spacing:-.03em;color:var(--cnl-ink)}
.cnl-line{display:block;overflow:hidden;padding:0 .06em .1em;margin-bottom:-.1em}
.cnl-line-in{display:inline-block;transform-origin:0 100%}
.cnl-sub{margin-top:26px;max-width:40ch;font-size:15.5px;line-height:1.8;color:var(--cnl-mute)}
.cnl-hero-cta{margin-top:22px}
.cnl-hero-stage{margin-top:72px;position:relative}
.cnl-vista.cnl-hero-vista{border-radius:0;clip-path:inset(0 var(--cnl-in) round var(--cnl-r))}

.cnl-vista{position:relative;overflow:hidden;border-radius:14px;background:#33403f;isolation:isolate;contain:paint}
.cnl-vista-media{position:absolute;left:0;right:0;top:-8%;bottom:-8%;will-change:transform}
.cnl-vista-drift{position:absolute;inset:0;will-change:transform}
.cnl-ridges,.cnl-img{position:absolute;inset:0;width:100%;height:100%;display:block;max-width:none}
.cnl-img{object-fit:cover;opacity:0;transition:opacity 1.1s ease}
.cnl-img[data-ok=true]{opacity:1}
.cnl-vista-shade{position:absolute;inset:0;pointer-events:none;background:linear-gradient(180deg,rgba(8,12,18,.04) 30%,rgba(8,12,18,.3))}
:where(.dark) .cnl-root[data-scheme=auto] .cnl-vista-shade,.cnl-root[data-scheme=dark] .cnl-vista-shade{background:linear-gradient(180deg,rgba(6,8,12,.2),rgba(6,8,12,.5))}

.cnl-chat{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:22px;padding:72px 20px 84px}
.cnl-b{display:flex;gap:12px;border-radius:12px;font-size:13.5px;line-height:1.6;box-shadow:0 24px 50px -24px rgba(0,0,0,.55),0 2px 6px -2px rgba(0,0,0,.18)}
.cnl-b-dot{width:7px;height:7px;border-radius:50%;flex:none;margin-top:.62em}
.cnl-b-alert{background:var(--cnl-dark);color:#f2f2ef;padding:14px 22px 14px 16px;max-width:290px;margin-left:110px}
.cnl-b-alert .cnl-b-dot{background:var(--cnl-accent)}
.cnl-b-agent{position:relative;background:#fff;color:#151515;overflow:hidden;max-width:290px;margin-right:60px}
.cnl-b-agent .cnl-b-dot{background:var(--cnl-agent)}
.cnl-b-in{display:flex;gap:12px;padding:16px 22px 16px 16px}
.cnl-b-text [data-w]{display:inline-block}
.cnl-b-link{display:inline-flex;align-items:center;gap:4px;margin-top:10px;color:var(--cnl-agent);font-weight:500}
.cnl-b-link:hover{text-decoration:underline;text-underline-offset:3px}
.cnl-typing{position:absolute;left:0;top:0;width:64px;height:40px;display:flex;align-items:center;justify-content:center;gap:4px;opacity:0;visibility:hidden}
.cnl-typing i{width:5px;height:5px;border-radius:50%;background:#9a9c98;animation:cnl-bob 1s ease-in-out infinite}
.cnl-typing i:nth-child(2){animation-delay:.15s}
.cnl-typing i:nth-child(3){animation-delay:.3s}
.cnl-voice{display:flex;align-items:center;gap:12px;height:38px;padding:0 15px 0 13px;border-radius:10px;background:var(--cnl-dark);color:#f2f2ef;font-size:13.5px;white-space:nowrap;overflow:hidden;box-shadow:0 24px 50px -24px rgba(0,0,0,.55)}
.cnl-voice [data-w]{display:inline-block}
.cnl-eq{display:flex;align-items:center;gap:2px;height:14px;flex:none}
.cnl-eq i{width:2px;height:100%;border-radius:2px;background:currentColor;transform-origin:50% 50%;animation:cnl-eq .9s ease-in-out infinite}
.cnl-eq i:nth-child(2){animation-delay:-.3s}
.cnl-eq i:nth-child(3){animation-delay:-.6s}
.cnl-eq i:nth-child(4){animation-delay:-.15s}
.cnl-powered{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:rgba(255,255,255,.62);margin-top:-4px}
.cnl-powered b{font-weight:600;color:rgba(255,255,255,.82);letter-spacing:-.02em;font-size:13px}
.cnl-scenes{position:absolute;left:50%;bottom:20px;transform:translateX(-50%);display:flex;gap:6px;padding:4px;border-radius:999px;background:rgba(12,14,18,.28);-webkit-backdrop-filter:blur(12px);backdrop-filter:blur(12px)}
.cnl-scene{position:relative;height:28px;padding:0 13px;white-space:nowrap;border-radius:999px;font-size:12px;color:rgba(255,255,255,.78);overflow:hidden;transition:background-color .3s,color .3s}
.cnl-scene:hover{color:#fff}
.cnl-scene[aria-pressed=true]{background:rgba(255,255,255,.16);color:#fff}
.cnl-scene i{position:absolute;left:12px;right:12px;bottom:4px;height:1.5px;border-radius:2px;background:#fff;transform-origin:0 50%;transform:scaleX(0)}
.cnl-scene[aria-pressed=true] i{transform:scaleX(var(--cnl-cp,0))}
.cnl-live{position:absolute;top:18px;right:18px;display:inline-flex;align-items:center;gap:8px;height:28px;padding:0 12px;border-radius:999px;background:rgba(12,14,18,.28);-webkit-backdrop-filter:blur(12px);backdrop-filter:blur(12px);color:#fff;font:500 11px/1 var(--cnl-mono);letter-spacing:.04em}
.cnl-live::before{content:"";width:6px;height:6px;border-radius:50%;background:#4ade80;box-shadow:0 0 0 3px rgba(74,222,128,.25);animation:cnl-pulse 2s ease-in-out infinite}
.cnl-live b{font-weight:600;font-variant-numeric:tabular-nums}

.cnl-logos{padding:84px 0 24px;text-align:center}
.cnl-logos-label{font-size:13px;color:var(--cnl-faint);margin-bottom:30px;padding:0 20px}
.cnl-marquee{position:relative;overflow:hidden;-webkit-mask-image:linear-gradient(90deg,transparent,#000 14%,#000 86%,transparent);mask-image:linear-gradient(90deg,transparent,#000 14%,#000 86%,transparent)}
.cnl-track{display:flex;align-items:center;width:max-content;animation:cnl-marquee 42s linear infinite}
.cnl-marquee:hover .cnl-track{animation-play-state:paused}
.cnl-logo{display:flex;align-items:center;justify-content:center;height:56px;padding:0 44px;filter:grayscale(1);opacity:.62;transition:filter .45s,opacity .45s,transform .45s var(--cnl-ease)}
.cnl-logo:hover{filter:none;opacity:1;transform:translateY(-2px)}
:where(.dark) .cnl-root[data-scheme=auto] .cnl-logo,.cnl-root[data-scheme=dark] .cnl-logo{filter:grayscale(1) invert(1) brightness(1.4)}
:where(.dark) .cnl-root[data-scheme=auto] .cnl-logo:hover,.cnl-root[data-scheme=dark] .cnl-logo:hover{filter:grayscale(1) invert(1) brightness(1.8)}
.cnl-logo-img{display:block;max-width:none;height:28px;width:auto}
.cnl-wm{display:inline-flex;align-items:center;gap:8px;white-space:nowrap}
.cnl-wm-script{position:relative;font-family:var(--cnl-serif);font-style:italic;font-weight:700;font-size:27px;letter-spacing:-.04em;padding-bottom:4px}
.cnl-wm-script .cnl-svg{position:absolute;left:-4px;bottom:-2px}
.cnl-wm-badge{font:500 12.5px/1 var(--cnl-sans);letter-spacing:.28em}
.cnl-wm-badge i{width:28px;height:28px;border-radius:50%;display:flex;align-items:center;justify-content:center;color:#fff}
.cnl-wm-heavy{font:800 22px/1 var(--cnl-sans);letter-spacing:-.045em;color:#151515}
.cnl-wm-round{font:800 25px/1 ui-rounded,"SF Pro Rounded","Nunito",var(--cnl-sans);letter-spacing:-.03em}
.cnl-wm-mono{font:600 14px/1 var(--cnl-mono);letter-spacing:.16em}
.cnl-wm-serif{font-family:var(--cnl-serif);font-size:24px;letter-spacing:-.01em;font-variant:small-caps}

.cnl-way{padding:130px 24px 70px;text-align:center}
.cnl-h2{font-family:var(--cnl-serif);font-weight:400;font-size:clamp(38px,5.2vw,56px);line-height:1.08;letter-spacing:-.028em;margin-top:22px}
.cnl-h2 span{display:block}
.cnl-h2 [data-word]{display:inline}

.cnl-canvas{position:relative}
.cnl-canvas-pin{display:grid;grid-template-columns:minmax(0,4.6fr) minmax(0,7.4fr);gap:56px;align-items:center;padding:28px 48px;max-width:1440px;margin:0 auto}
.cnl-canvas-name{display:flex;align-items:center;gap:16px}
.cnl-canvas-name h3{font-size:30px;font-weight:400;letter-spacing:-.03em}
.cnl-orb{position:relative;width:36px;height:36px;border-radius:10px;background:var(--cnl-card);box-shadow:0 0 0 1px var(--cnl-line),0 6px 16px -8px rgba(0,0,0,.3);flex:none}
.cnl-orb::before{content:"";position:absolute;inset:7px;border-radius:50%;background:radial-gradient(circle at 32% 30%,#fff 0 8%,transparent 30%),conic-gradient(from 210deg,#ff9a76,#f6c1ff,#8ab4ff,#9ff0d5,#ffd38a,#ff9a76);filter:saturate(1.1);animation:cnl-spin 9s linear infinite}
.cnl-orb.is-sm{width:22px;height:22px;border-radius:50%;box-shadow:none;background:transparent}
.cnl-orb.is-sm::before{inset:0}
.cnl-canvas-text{margin-top:24px;max-width:38ch;font-size:14.5px;line-height:1.85;color:var(--cnl-mute)}
.cnl-steps{margin-top:44px}
.cnl-steps li{position:relative;border-top:1px solid var(--cnl-line)}
.cnl-steps li:last-child{border-bottom:1px solid var(--cnl-line)}
.cnl-step-bar{position:absolute;left:0;right:0;top:-1px;height:1px;overflow:hidden}
.cnl-step-bar i{display:block;height:100%;background:var(--cnl-ink);transform-origin:0 50%;transform:scaleX(0);transition:transform .2s linear}
.cnl-steps li.is-on .cnl-step-bar i{transform:scaleX(var(--cnl-sp,1))}
.cnl-step-btn{display:flex;align-items:baseline;gap:12px;width:100%;padding:18px 0;font-size:15px;color:var(--cnl-mute);transition:color .3s}
.cnl-step-btn:hover,.cnl-steps li.is-on .cnl-step-btn{color:var(--cnl-ink)}
.cnl-step-num{font:400 13px/1 var(--cnl-mono);color:var(--cnl-faint);transition:color .3s}
.cnl-steps li.is-on .cnl-step-num{color:var(--cnl-accent)}
.cnl-step-body{display:grid;grid-template-rows:0fr;transition:grid-template-rows .55s var(--cnl-ease)}
.cnl-step-body>div{overflow:hidden}
.cnl-step-body p{padding:0 0 20px 0;font-size:13.5px;line-height:1.85;color:var(--cnl-mute);max-width:42ch;opacity:0;transform:translateY(-6px);transition:opacity .4s,transform .5s var(--cnl-ease)}
.cnl-steps li.is-on .cnl-step-body{grid-template-rows:1fr}
.cnl-steps li.is-on .cnl-step-body p{opacity:1;transform:none;transition-delay:.12s}
.cnl-canvas-vista{height:620px}

.cnl-app{position:absolute;left:50%;top:50%;width:min(390px,calc(100% - 28px));transform:translate(-50%,-50%);background:var(--cnl-card);color:var(--cnl-card-ink);border-radius:14px;box-shadow:0 40px 90px -30px rgba(0,0,0,.65),0 0 0 1px rgba(0,0,0,.05)}
.cnl-app-head{position:relative;display:flex;align-items:center;justify-content:center;height:50px;padding:0 14px;border-bottom:1px solid var(--cnl-card-line)}
.cnl-app-head .cnl-orb{position:absolute;left:14px;top:14px}
.cnl-app-title{font-size:13.5px;font-weight:600;letter-spacing:-.01em;animation:cnl-roll-in .55s var(--cnl-ease) both}
.cnl-app-step{position:absolute;right:14px;font:500 10.5px/1 var(--cnl-mono);color:var(--cnl-card-mute);letter-spacing:.04em}
.cnl-app-body{padding:14px 14px 16px;overflow:hidden}
.cnl-seg{position:relative;display:grid;grid-template-columns:repeat(3,1fr);padding:3px;border-radius:9px;background:var(--cnl-card-soft)}
.cnl-seg::before{content:"";position:absolute;top:3px;bottom:3px;left:3px;width:calc((100% - 6px) / 3);border-radius:7px;background:var(--cnl-card);box-shadow:0 1px 3px rgba(0,0,0,.12),0 0 0 1px rgba(0,0,0,.03);transform:translateX(calc(var(--cnl-i,0) * 100%));transition:transform .5s var(--cnl-ease)}
.cnl-seg button{position:relative;z-index:1;height:30px;display:flex;align-items:center;justify-content:center;gap:6px;font-size:12px;color:var(--cnl-card-mute);border-radius:7px;transition:color .25s}
.cnl-seg button[aria-selected=true]{color:var(--cnl-card-ink);font-weight:600}
.cnl-seg button[aria-selected=true] .cnl-svg{color:var(--cnl-accent)}
.cnl-lbl{margin-top:16px}
.cnl-lbl b{display:block;font-size:12.5px;font-weight:600}
.cnl-lbl span{display:block;font-size:11.5px;color:var(--cnl-card-mute);margin-top:3px}
.cnl-row{display:flex;align-items:center;justify-content:space-between;gap:14px;padding:11px 2px;border-bottom:1px solid var(--cnl-card-line)}
.cnl-row:last-of-type{border-bottom:0}
.cnl-row b{display:block;font-size:12.5px;font-weight:500}
.cnl-row span{display:block;font-size:11px;color:var(--cnl-card-mute);margin-top:2px}
.cnl-rule{margin-top:12px;font-size:11.5px;line-height:1.6;color:var(--cnl-card-mute)}
.cnl-rule em{font-style:normal;color:var(--cnl-card-ink);background:color-mix(in oklab,var(--cnl-accent) 14%,transparent);border-radius:4px;padding:1px 4px}
.cnl-run{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;height:38px;margin-top:14px;border-radius:9px;background:var(--cnl-card-ink);color:var(--cnl-card);font-size:12.5px;font-weight:600;transition:transform .2s,opacity .2s}
.cnl-run:active{transform:scale(.985)}
.cnl-run:disabled{opacity:.5;cursor:default}
.cnl-feed{margin-top:10px;display:flex;flex-direction:column;gap:4px;min-height:108px}
.cnl-feed li{display:grid;grid-template-columns:auto 1fr auto auto;align-items:center;gap:8px;font-size:11px;padding:5px 8px;border-radius:7px;background:var(--cnl-card-soft);animation:cnl-rise .35s var(--cnl-ease) both}
.cnl-feed li span{color:var(--cnl-card-mute);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cnl-feed li code{font:10.5px var(--cnl-mono);color:var(--cnl-card-mute)}
.cnl-tag{--tone:#16a34a;display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:999px;background:color-mix(in oklab,var(--tone) 16%,transparent);font-size:11px;font-style:normal;font-weight:600}
.cnl-tag::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--tone)}
.cnl-tag[data-o=flagged]{--tone:var(--cnl-accent)}

.cnl-call{padding:150px 24px 40px}
.cnl-sec-head{text-align:center;display:flex;flex-direction:column;align-items:center}
.cnl-sec-text{margin-top:20px;max-width:46ch;font-size:15px;line-height:1.8;color:var(--cnl-mute)}
.cnl-call-vista{max-width:1180px;margin:56px auto 0;height:640px}
.cnl-call-in{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;gap:18px;padding:40px}
.cnl-player{width:440px;background:rgba(11,11,12,.92);color:#f1f1ee;border-radius:16px;padding:16px;box-shadow:0 40px 90px -30px rgba(0,0,0,.7);-webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px)}
.cnl-proof{position:relative;border-radius:10px;overflow:hidden;margin-bottom:14px}
.cnl-proof img{position:absolute;inset:0;width:100%;height:100%;display:block}
.cnl-proof span{position:absolute;border:2px solid #fff;outline:2px solid var(--cnl-accent)}
.cnl-proof em{position:absolute;left:-4px;bottom:calc(100% + 6px);display:flex;align-items:center;gap:7px;padding:4px 10px;border-radius:10px;background:var(--cnl-dark);color:#f2f2ef;font-size:12px;font-style:normal;white-space:nowrap}
.cnl-proof em::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--cnl-accent)}
.cnl-said li{display:grid;grid-template-columns:1fr auto;gap:2px 12px;padding:12px 0;border-bottom:1px solid var(--cnl-card-line);font-size:13.5px}
.cnl-said b{font-weight:600}
.cnl-said em{display:flex;align-items:center;gap:7px;font-size:12px;font-style:normal}
.cnl-said em::before{content:"";width:7px;height:7px;border-radius:50%;background:#94a3b8}
.cnl-said .is-found em::before{background:var(--cnl-accent)}
.cnl-said span{grid-column:1/-1;color:var(--cnl-card-mute)}
.cnl-player-who{min-width:0;flex:1}
.cnl-player-who b{display:block;font-size:13.5px;font-weight:600}
.cnl-player-who span{display:block;font-size:11.5px;color:rgba(255,255,255,.55)}
.cnl-mem{width:270px;background:var(--cnl-card);color:var(--cnl-card-ink);border-radius:16px;padding:16px;box-shadow:0 40px 90px -30px rgba(0,0,0,.6);align-self:center}
.cnl-mem h3{margin:0;font:500 10px/1 var(--cnl-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--cnl-card-mute)}

.cnl-stats{padding:120px 24px 40px;max-width:1240px;margin:0 auto}
.cnl-stats-head{display:flex;align-items:end;justify-content:space-between;gap:24px;flex-wrap:wrap}
.cnl-stats-head h2{margin-top:18px}
.cnl-stat-grid{display:grid;grid-template-columns:repeat(4,1fr);margin-top:52px;border-top:1px solid var(--cnl-line)}
.cnl-stat{padding:28px 24px 8px 0}
.cnl-stat+.cnl-stat{padding-left:24px;border-left:1px solid var(--cnl-line)}
.cnl-stat small{display:block;height:16px;font:500 10.5px/1 var(--cnl-mono);color:var(--cnl-faint);letter-spacing:.04em}
.cnl-stat b{display:block;margin-top:10px;font-family:var(--cnl-serif);font-weight:400;font-size:clamp(46px,5.2vw,66px);line-height:1;letter-spacing:-.03em;font-variant-numeric:tabular-nums}
.cnl-stat span{display:block;margin-top:12px;font-size:13.5px;color:var(--cnl-mute);max-width:22ch}


.cnl-cta{padding:40px 24px 0}
.cnl-cta-vista{height:clamp(540px,86svh,780px)}
.cnl-cta-in{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:40px 22px;color:#fff}
.cnl-cta-in .cnl-kicker{color:#fff}
.cnl-cta-in .cnl-h2{font-size:clamp(42px,6.4vw,76px);text-shadow:0 2px 30px rgba(0,0,0,.25)}
.cnl-cta-in .cnl-sec-text{color:rgba(255,255,255,.78)}
.cnl-assure{display:flex;flex-wrap:wrap;justify-content:center;gap:8px 22px;margin-top:22px;font:500 10.5px/1 var(--cnl-mono);letter-spacing:.08em;text-transform:uppercase;color:rgba(255,255,255,.7)}
.cnl-assure li{display:flex;align-items:center;gap:7px}

.cnl-foot{padding:90px 28px 0;overflow:hidden}
.cnl-foot-top{display:grid;grid-template-columns:minmax(0,1.3fr) repeat(3,minmax(0,1fr));gap:40px;max-width:1240px;margin:0 auto}
.cnl-foot-brand p{margin-top:16px;max-width:30ch;font-size:13.5px;line-height:1.75;color:var(--cnl-mute)}
.cnl-foot h4{margin:0 0 14px;font:500 10.5px/1 var(--cnl-mono);letter-spacing:.1em;text-transform:uppercase;color:var(--cnl-faint)}
.cnl-foot-col li+li{margin-top:9px}
.cnl-foot-col a,.cnl-foot-col button{font-size:13.5px;color:var(--cnl-mute);transition:color .2s}
.cnl-foot-col a:hover,.cnl-foot-col button:hover{color:var(--cnl-ink)}
.cnl-foot-word{margin-top:70px;height:clamp(110px,19vw,290px);overflow:hidden;text-align:center;-webkit-mask-image:linear-gradient(180deg,#000 55%,transparent);mask-image:linear-gradient(180deg,#000 55%,transparent)}
.cnl-foot-word span{display:inline-flex;align-items:center;gap:.08em;font-family:var(--cnl-serif);font-size:clamp(150px,27vw,420px);line-height:.92;letter-spacing:-.05em;color:var(--cnl-ink)}
.cnl-foot-bottom{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;max-width:1240px;margin:0 auto;padding:22px 0 28px;border-top:1px solid var(--cnl-line);font-size:12.5px;color:var(--cnl-faint)}
.cnl-foot-bottom nav{display:flex;gap:18px}


@keyframes cnl-ping{0%{transform:scale(.6);opacity:.7}80%,100%{transform:scale(1.8);opacity:0}}
@keyframes cnl-bob{0%,100%{transform:translateY(0);opacity:.5}50%{transform:translateY(-3px);opacity:1}}
@keyframes cnl-eq{0%,100%{transform:scaleY(.3)}50%{transform:scaleY(1)}}
@keyframes cnl-pulse{0%,100%{opacity:1}50%{opacity:.45}}
@keyframes cnl-marquee{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@keyframes cnl-spin{to{transform:rotate(360deg)}}
@keyframes cnl-roll-in{from{transform:translateY(60%);opacity:0;filter:blur(4px)}to{transform:none;opacity:1;filter:none}}
@keyframes cnl-rise{from{transform:translateY(8px);opacity:0}to{transform:none;opacity:1}}
@keyframes cnl-pop{from{transform:translateY(10px) scale(.96);opacity:0}to{transform:none;opacity:1}}
@keyframes cnl-fade{from{opacity:0}to{opacity:1}}
@keyframes cnl-word{from{transform:translateY(.35em);opacity:0;filter:blur(6px)}to{transform:none;opacity:1;filter:none}}
@keyframes cnl-bar{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes cnl-shake{0%,100%{transform:none}25%{transform:translateX(-6px)}75%{transform:translateX(6px)}}

@media (max-width:1023px){
.cnl-canvas-pin{grid-template-columns:1fr;gap:40px;padding:20px 24px}
.cnl-canvas-vista{height:600px}
.cnl-stat-grid{grid-template-columns:repeat(2,1fr)}
.cnl-stat:nth-child(3){padding-left:0;border-left:0}
.cnl-stat:nth-child(n+3){border-top:1px solid var(--cnl-line)}
.cnl-call-vista{height:auto}
.cnl-call-in{position:relative;flex-direction:column;padding:48px 20px}
.cnl-player{width:min(440px,100%)}
.cnl-mem{width:min(440px,100%)}
.cnl-foot-top{grid-template-columns:repeat(3,1fr)}
.cnl-foot-brand{grid-column:1/-1}
}
@media (max-width:860px){
.cnl-links,.cnl-signin{display:none}
.cnl-burger{display:inline-flex}
.cnl-nav{padding:0 16px;gap:12px}
.cnl-nav-end{margin-left:auto;gap:10px}
.cnl-brand{min-width:0}
}
@media (max-width:640px){
.cnl-theme-toggle:not(.is-sheet){width:34px;padding:0}
.cnl-theme-toggle:not(.is-sheet) .cnl-theme-toggle-label{display:none}
.cnl-root{--cnl-in:12px}
.cnl-hero{padding-top:28px}
.cnl-hero-stage{margin-top:52px}
.cnl-chat{padding:64px 16px 80px;gap:16px}
.cnl-b-alert,.cnl-b-agent{margin:0;max-width:min(300px,100%)}
.cnl-b-alert{align-self:flex-end}
.cnl-b-agent{align-self:flex-start}
.cnl-voice{font-size:12.5px}
.cnl-live{top:12px;right:12px}
.cnl-scene{padding:0 10px;font-size:11.5px}
.cnl-logo{padding:0 28px}
.cnl-way{padding:96px 20px 48px}
.cnl-canvas-pin{padding:12px 16px}
.cnl-canvas-vista{height:590px}
.cnl-call{padding:110px 16px 24px}
.cnl-call-in{padding:28px 12px}
.cnl-player{padding:14px}
.cnl-stats{padding:96px 20px 24px}
.cnl-stat-grid{grid-template-columns:1fr}
.cnl-stat,.cnl-stat+.cnl-stat{padding:24px 0 8px;border-left:0}
.cnl-stat+.cnl-stat{border-top:1px solid var(--cnl-line)}
.cnl-cta{padding:24px 12px 0}
.cnl-foot{padding:70px 20px 0}
.cnl-foot-top{grid-template-columns:1fr 1fr}
}
@media (prefers-reduced-motion:reduce){
.cnl-track,.cnl-orb::before,.cnl-badge-dot::after,.cnl-eq i,.cnl-typing i,.cnl-live::before,.cnl-golive b::before,.cnl-clock.is-live::before{animation:none}
.cnl-quote>span,.cnl-cite,.cnl-file,.cnl-feed li,.cnl-mem-list li,.cnl-app-title,.cnl-sheet,.cnl-sheet-links a,.cnl-sheet-links button,.cnl-outcome,.cnl-sent,.cnl-dialog,.cnl-dialog-box,.cnl-done i{animation-duration:.01ms}
.cnl-roll>span,.cnl-roll::after,.cnl-img,.cnl-step-body,.cnl-step-body p,.cnl-logo,.cnl-drop-icons span,.cnl-seg::before,.cnl-switch::after{transition:none}
.cnl-track{flex-wrap:wrap;justify-content:center;width:auto}
.cnl-logo[aria-hidden=true]{display:none}
}
`

function watchScheme(onChange: () => void) {
  const observer = new MutationObserver(onChange)
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-scheme"] })
  return () => observer.disconnect()
}

const useIso = typeof window !== "undefined" ? React.useLayoutEffect : React.useEffect

function useReduced() {
  const [r, setR] = React.useState(false)
  React.useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return
    const m = window.matchMedia("(prefers-reduced-motion: reduce)")
    const f = () => setR(m.matches)
    f()
    m.addEventListener("change", f)
    return () => m.removeEventListener("change", f)
  }, [])
  return r
}

function useVisible(ref: React.RefObject<HTMLElement | null>, threshold = 0.2) {
  const [v, setV] = React.useState(false)
  React.useEffect(() => {
    const el = ref.current
    if (!el) return
    if (typeof IntersectionObserver === "undefined") {
      setV(true)
      return
    }
    const io = new IntersectionObserver(([e]) => setV(e.isIntersecting), { threshold })
    io.observe(el)
    return () => io.disconnect()
  }, [ref, threshold])
  return v
}

const ICONS = {
  chev: <path d="m9 6 6 6-6 6" />,
  arrow: <path d="M5 12h14M13 6l6 6-6 6" />,
  chat: <path d="M4 5h16v11H9l-5 4z" />,
  mic: (
    <>
      <rect x="9" y="3" width="6" height="11" rx="3" />
      <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
    </>
  ),
  multi: (
    <>
      <rect x="3" y="8" width="12" height="12" rx="2" />
      <path d="M9 4h9a2 2 0 0 1 2 2v9" />
    </>
  ),
  folder: <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />,
  doc: (
    <>
      <path d="M6 3h8l4 4v14H6z" />
      <path d="M14 3v4h4" />
    </>
  ),
  image: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <circle cx="9" cy="10" r="2" />
      <path d="m21 16-5-5-9 9" />
    </>
  ),
  music: (
    <>
      <path d="M9 18V5l11-2v13" />
      <circle cx="6" cy="18" r="3" />
      <circle cx="17" cy="16" r="3" />
    </>
  ),
  play: <path d="M8 5v14l11-7z" fill="currentColor" stroke="none" />,
  pause: (
    <>
      <rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none" />
      <rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none" />
    </>
  ),
  restart: (
    <>
      <path d="M3 12a9 9 0 1 0 3-6.7" />
      <path d="M3 4v5h5" />
    </>
  ),
  sound: (
    <>
      <path d="M4 9v6h4l5 4V5L8 9z" />
      <path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12" />
    </>
  ),
  mute: (
    <>
      <path d="M4 9v6h4l5 4V5L8 9z" />
      <path d="m17 9 5 6M22 9l-5 6" />
    </>
  ),
  check: <path d="m5 12 5 5 9-10" />,
  x: <path d="M6 6l12 12M18 6 6 18" />,
  menu: <path d="M4 9h16M4 15h16" />,
  phone: <path d="M5 4h4l2 5-2.5 1.5a11 11 0 0 0 5 5L15 13l5 2v4a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2" />,
  globe: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18" />
    </>
  ),
  mail: (
    <>
      <rect x="3" y="5" width="18" height="14" rx="2" />
      <path d="m3 7 9 6 9-6" />
    </>
  ),
  whats: <path d="M4 20l1.4-4.2A8 8 0 1 1 8.6 19z" />,
  shield: <path d="M12 3 5 6v6c0 4.5 3 7.5 7 9 4-1.5 7-4.5 7-9V6z" />,
  spark: <path d="M12 3v5M12 16v5M3 12h5M16 12h5M6 6l3 3M15 15l3 3M6 18l3-3M15 9l3-3" />,
  memory: (
    <>
      <path d="M12 3a6 6 0 0 0-6 6c0 2.4 1.3 3.8 2.5 5 .8.8 1.5 1.7 1.5 3h4c0-1.3.7-2.2 1.5-3 1.2-1.2 2.5-2.6 2.5-5a6 6 0 0 0-6-6z" />
      <path d="M10 21h4" />
    </>
  ),
  user: (
    <>
      <circle cx="12" cy="8" r="4" />
      <path d="M4 21a8 8 0 0 1 16 0" />
    </>
  ),
  bolt: <path d="M13 3 5 14h6l-1 7 8-11h-6z" />,
  sun: (
    <>
      <circle cx="12" cy="12" r="4.5" />
      <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
    </>
  ),
  moon: <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />,
}

type CnlIconName = keyof typeof ICONS

function Icon({ name, size = 16, stroke = 1.7 }: { name: CnlIconName; size?: number; stroke?: number }) {
  return (
    <svg className="cnl-svg" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {ICONS[name]}
    </svg>
  )
}

function Mark({ size = 22 }: { size?: number }) {
  const h = Math.round((size * 28.67) / 32)
  return (
    <span
      className="cnl-svg cnl-mark-icon"
      style={{
        display: "inline-block",
        width: size,
        height: h,
        backgroundColor: "currentColor",
        WebkitMask: `url(${logoUrl}) no-repeat center / contain`,
        mask: `url(${logoUrl}) no-repeat center / contain`,
        verticalAlign: "middle",
        flexShrink: 0,
      }}
      aria-hidden="true"
    />
  )
}

function Ridges({ tones }: { tones: string[] }) {
  const id = "cnl" + React.useId().replace(/[^a-zA-Z0-9]/g, "")
  const t = tones.length >= 6 ? tones : PALETTES.fog.ridges
  return (
    <svg className="cnl-ridges" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id={id + "s"} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={t[0]} />
          <stop offset="0.7" stopColor={t[1]} />
        </linearGradient>
      </defs>
      <rect width="1600" height="900" fill={"url(#" + id + "s)"} />
      <path d={ridgePath(3, 470, 70)} fill={t[2]} opacity="0.75" />
      <path d={ridgePath(11, 560, 80)} fill={t[3]} opacity="0.85" />
      <path d={ridgePath(23, 660, 70)} fill={t[4]} />
      <path d={ridgePath(41, 780, 60)} fill={t[5]} />
    </svg>
  )
}

function Vista({
  src,
  tones,
  className,
  style,
  children,
  eager,
}: {
  src?: string
  tones: string[]
  className?: string
  style?: React.CSSProperties
  children?: React.ReactNode
  eager?: boolean
}) {
  const [state, setState] = React.useState("load")
  const img = React.useRef(null as HTMLImageElement | null)
  React.useEffect(() => {
    const el = img.current
    setState(el && el.complete && el.naturalWidth ? "ok" : "load")
  }, [src])
  return (
    <div className={"cnl-vista" + (className ? " " + className : "")} style={style}>
      <div className="cnl-vista-media" data-vista-media="">
        <div className="cnl-vista-drift" data-vista-drift="">
          <Ridges tones={tones} />
          {src && state !== "fail" ? (
            <img
              ref={img}
              className="cnl-img"
              src={src}
              alt=""
              decoding="async"
              loading={eager ? "eager" : "lazy"}
              data-ok={state === "ok" ? "true" : "false"}
              onLoad={() => setState("ok")}
              onError={() => setState("fail")}
            />
          ) : null}
        </div>
      </div>
      <div className="cnl-vista-shade" aria-hidden="true" />
      {children}
    </div>
  )
}

function Pill({
  label,
  href,
  onClick,
  size,
  tone,
  type,
  disabled,
  reduced,
}: {
  label: string
  href?: string
  onClick?: (e: React.MouseEvent) => void
  size?: "lg"
  tone?: "light"
  type?: "submit" | "button"
  disabled?: boolean
  reduced?: boolean
}) {
  const ref = React.useRef(null as HTMLElement | null)
  const cls = "cnl-pill" + (size ? " is-lg" : "") + (tone ? " is-light" : "")
  const move = (e: React.PointerEvent) => {
    const el = ref.current
    if (!el || reduced || e.pointerType !== "mouse") return
    const r = el.getBoundingClientRect()
    gsap.to(el, { x: (e.clientX - r.left - r.width / 2) * 0.22, y: (e.clientY - r.top - r.height / 2) * 0.3, duration: 0.4, ease: "power3.out" })
  }
  const leave = () => {
    if (ref.current) gsap.to(ref.current, { x: 0, y: 0, duration: 0.7, ease: "elastic.out(1,0.45)" })
  }
  const inner = (
    <span className="cnl-roll" data-t={label}>
      <span>{label}</span>
    </span>
  )
  if (href)
    return (
      <a ref={(n) => { ref.current = n }} className={cls} href={href} onClick={onClick} onPointerMove={move} onPointerLeave={leave} data-magnetic="">
        {inner}
      </a>
    )
  return (
    <button ref={(n) => { ref.current = n }} className={cls} type={type || "button"} onClick={onClick} disabled={disabled} onPointerMove={move} onPointerLeave={leave} data-magnetic="">
      {inner}
    </button>
  )
}

function Words({ text }: { text: string }) {
  const ws = splitWords(text)
  return (
    <>
      {ws.map((w, k) => (
        <React.Fragment key={k}>
          <span data-w="">{w}</span>
          {k < ws.length - 1 ? " " : ""}
        </React.Fragment>
      ))}
    </>
  )
}

/* ------------------------------------------------------------------ nav */

function Nav({
  brand,
  logo,
  nav,
  login,
  action,
  scheme,
  onToggleScheme,
  onNav,
  reduced,
}: {
  brand: string
  logo?: React.ReactNode
  nav: CnlLink[]
  login: CnlLink | null
  action: CnlLink
  scheme: "light" | "dark"
  onToggleScheme: () => void
  onNav: (href: string | undefined, e?: React.MouseEvent) => void
  reduced: boolean
}) {
  const [scrolled, setScrolled] = React.useState(false)
  const [hidden, setHidden] = React.useState(false)
  const [open, setOpen] = React.useState(false)
  const links = React.useRef(null as HTMLDivElement | null)

  React.useEffect(() => {
    let last = window.scrollY
    const on = () => {
      const y = window.scrollY
      setScrolled(y > 8)
      if (y > 640 && y - last > 6) setHidden(true)
      else if (last - y > 6 || y < 640) setHidden(false)
      last = y
    }
    on()
    window.addEventListener("scroll", on, { passive: true })
    return () => window.removeEventListener("scroll", on)
  }, [])

  React.useEffect(() => {
    if (!open) return
    const k = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false)
    window.addEventListener("keydown", k)
    return () => window.removeEventListener("keydown", k)
  }, [open])

  const hover = (e: React.PointerEvent | React.FocusEvent) => {
    const box = links.current
    const el = e.currentTarget as HTMLElement
    if (!box) return
    box.style.setProperty("--cnl-lx", el.offsetLeft + "px")
    box.style.setProperty("--cnl-lw", el.offsetWidth + "px")
    box.style.setProperty("--cnl-lo", "1")
  }
  const out = () => links.current && links.current.style.setProperty("--cnl-lo", "0")
  const act = (e: React.MouseEvent) => onNav(action.href, e)

  return (
    <header className={"cnl-nav" + (scrolled ? " is-scrolled" : "") + (hidden && !open ? " is-hidden" : "")}>
      <a className="cnl-brand" href="#top" onClick={(e) => onNav("#top", e)} aria-label={brand + ", home"}>
        {logo || <Mark />}
        <span>{brand}</span>
      </a>
      <nav className="cnl-links" ref={links} aria-label="Main" onPointerLeave={out}>
        {nav.map((l) => (
          <a key={l.label} className="cnl-link" href={l.href || "#"} onPointerEnter={hover} onFocus={hover} onBlur={out} onClick={(e) => onNav(l.href, e)}>
            {l.label}
          </a>
        ))}
      </nav>
      <div className="cnl-nav-end">
        {login ? (
          <a className="cnl-signin" href={login.href || "#"}>
            {login.label}
          </a>
        ) : null}
        <button
          type="button"
          className="cnl-theme-toggle"
          onClick={onToggleScheme}
          aria-label={scheme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          title={scheme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
        >
          <Icon name={scheme === "dark" ? "sun" : "moon"} size={15} />
          <span className="cnl-theme-toggle-label">{scheme === "dark" ? "Light" : "Dark"}</span>
        </button>
        <Pill label={action.label} href={action.href} onClick={act} reduced={reduced} />
        <button className="cnl-burger" aria-label="Open menu" aria-expanded={open} onClick={() => setOpen(true)}>
          <Icon name="menu" size={18} />
        </button>
      </div>
      {open ? (
        <div className="cnl-sheet" role="dialog" aria-modal="true" aria-label="Menu">
          <div className="cnl-sheet-top">
            <span className="cnl-brand">
              {logo || <Mark />}
              <span>{brand}</span>
            </span>
            <button className="cnl-burger" aria-label="Close menu" onClick={() => setOpen(false)} autoFocus>
              <Icon name="x" size={18} />
            </button>
          </div>
          <div className="cnl-sheet-links">
            {nav.map((l, k) => (
              <a
                key={l.label}
                href={l.href || "#"}
                style={{ animationDelay: 60 + k * 50 + "ms" }}
                onClick={(e) => {
                  setOpen(false)
                  onNav(l.href, e)
                }}
              >
                {l.label}
              </a>
            ))}
          </div>
          <div className="cnl-sheet-end">
            <button
              type="button"
              className="cnl-theme-toggle is-sheet"
              onClick={onToggleScheme}
              aria-label={scheme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            >
              <Icon name={scheme === "dark" ? "sun" : "moon"} size={16} />
              <span>{scheme === "dark" ? "Light theme" : "Dark theme"}</span>
            </button>
            <Pill
              label={action.label}
              size="lg"
              onClick={(e) => {
                setOpen(false)
                act(e)
              }}
            />
            {login ? (
              <a className="cnl-signin" style={{ display: "inline" }} href={login.href || "#"}>
                {login.label}
              </a>
            ) : null}
          </div>
        </div>
      ) : null}
    </header>
  )
}

/* ------------------------------------------------------------------ hero */

function HeroChat({ scenarios, brand, reduced, heroNote, onNav }: { scenarios: CnlScenario[]; brand: string; reduced: boolean; heroNote: string; onNav: (href: string | undefined, e?: React.MouseEvent) => void }) {
  const [i, setI] = React.useState(0)
  const [hover, setHover] = React.useState(false)
  const wrap = React.useRef(null as HTMLDivElement | null)
  const alert = React.useRef(null as HTMLDivElement | null)
  const agent = React.useRef(null as HTMLDivElement | null)
  const typing = React.useRef(null as HTMLDivElement | null)
  const body = React.useRef(null as HTMLDivElement | null)
  const voice = React.useRef(null as HTMLDivElement | null)
  const tl = React.useRef(null as gsap.core.Timeline | null)
  const visible = useVisible(wrap, 0.15)
  const n = scenarios.length
  const s = scenarios[i % n]

  useIso(() => {
    const a = agent.current
    const c = alert.current
    const v = voice.current
    const t = typing.current
    const b = body.current
    const w = wrap.current
    if (!a || !c || !v || !t || !b || !w) return
    const ctx = gsap.context(() => {
      if (reduced) {
        w.style.setProperty("--cnl-cp", "1")
        return
      }
      const aw = a.offsetWidth
      const ah = a.offsetHeight
      const vw = v.offsetWidth
      const vh = v.offsetHeight
      const x = gsap.timeline({
        onUpdate: () => w.style.setProperty("--cnl-cp", String(x.progress())),
        onComplete: () => setI((k) => (k + 1) % n),
      })
      x.set([c, a, v, b], { autoAlpha: 0 })
      x.set(t, { autoAlpha: 1 })
      x.fromTo(c, { y: 26, scale: 0.92, filter: "blur(10px)" }, { autoAlpha: 1, y: 0, scale: 1, filter: "blur(0px)", duration: 0.85, ease: "expo.out" }, 0.25)
      x.fromTo(a, { width: 64, height: 40, y: 18, scale: 0.86 }, { autoAlpha: 1, y: 0, scale: 1, duration: 0.6, ease: "back.out(1.7)" }, 1.2)
      x.to(t, { autoAlpha: 0, duration: 0.2 }, 2.6)
      x.to(a, { width: aw, height: ah, duration: 0.85, ease: "expo.inOut" }, 2.55)
      x.set(b, { autoAlpha: 1 }, 2.95)
      x.fromTo(b.querySelectorAll("[data-w],[data-link]"), { autoAlpha: 0, y: 6 }, { autoAlpha: 1, y: 0, duration: 0.4, stagger: 0.024, ease: "power2.out" }, 2.95)
      x.fromTo(v, { width: vh, y: 16, scale: 0.9 }, { autoAlpha: 1, y: 0, scale: 1, duration: 0.5, ease: "back.out(1.6)" }, 4.35)
      x.to(v, { width: vw, duration: 0.8, ease: "expo.inOut" }, 4.7)
      x.fromTo(v.querySelectorAll("[data-w]"), { autoAlpha: 0 }, { autoAlpha: 1, duration: 0.18, stagger: 0.07 }, 5.05)
      x.add(() => {
        gsap.set([a, v], { clearProps: "width,height" })
      }, 5.6)
      x.to({}, { duration: 3.6 })
      x.to([c, a, v], { autoAlpha: 0, y: -18, filter: "blur(8px)", duration: 0.5, stagger: 0.07, ease: "power2.in" })
      tl.current = x
    }, w)
    return () => {
      ctx.revert()
      tl.current = null
    }
  }, [i, reduced, n, s.alert, s.reply, s.voice])

  React.useEffect(() => {
    const x = tl.current
    if (!x) return
    if (hover || !visible) x.pause()
    else x.resume()
  }, [hover, visible, i, reduced])

  return (
    <div className="cnl-chat" ref={wrap} onPointerEnter={() => setHover(true)} onPointerLeave={() => setHover(false)} onFocus={() => setHover(true)} onBlur={() => setHover(false)} data-chat="">
      {heroNote ? (
        <p className="cnl-live">{heroNote}</p>
      ) : null}
      <div className="cnl-b cnl-b-alert" ref={alert} data-depth="1.4">
        <span className="cnl-b-dot" aria-hidden="true" />
        <p>{s.alert}</p>
      </div>
      <div className="cnl-b cnl-b-agent" ref={agent} data-depth="0.8">
        <div className="cnl-typing" ref={typing} aria-hidden="true">
          <i />
          <i />
          <i />
        </div>
        <div className="cnl-b-in" ref={body}>
          <span className="cnl-b-dot" aria-hidden="true" />
          <div>
            <p className="cnl-b-text">
              <Words text={s.reply} />
            </p>
            {s.replyLink ? (
              <a className="cnl-b-link" data-link="" href={s.replyLink.href || "#"} onClick={(e) => onNav(s.replyLink ? s.replyLink.href : undefined, e)}>
                {s.replyLink.label}
              </a>
            ) : null}
          </div>
        </div>
      </div>
      <div className="cnl-voice" ref={voice} data-depth="0.4">
        <span className="cnl-eq" aria-hidden="true">
          <i />
          <i />
          <i />
          <i />
        </span>
        <span>
          <Words text={s.voice} />
        </span>
      </div>
      <p className="cnl-powered">
        Powered by <Mark size={14} />
        <b>{brand}</b>
      </p>
      {n > 1 ? (
        <div className="cnl-scenes" role="group" aria-label="Scenarios">
          {scenarios.map((sc, k) => (
            <button key={sc.label + k} className="cnl-scene" aria-pressed={k === i} onClick={() => setI(k)}>
              {sc.label}
              <i aria-hidden="true" />
            </button>
          ))}
        </div>
      ) : null}
    </div>
  )
}

function Hero({
  announcement,
  title,
  subtitle,
  primary,
  image,
  tones,
  height,
  scenarios,
  brand,
  reduced,
  heroNote,
  onNav,
}: {
  announcement: CnlLink | null
  title: string
  subtitle: string
  primary: CnlLink
  image?: string
  tones: string[]
  height: string
  scenarios: CnlScenario[]
  brand: string
  reduced: boolean
  heroNote: string
  onNav: (href: string | undefined, e?: React.MouseEvent) => void
}) {
  const lines = splitTitle(title)
  return (
    <section className="cnl-hero" data-sec="top">
      <div className="cnl-hero-copy">
        {announcement ? (
          <a className="cnl-badge" data-intro="" href={announcement.href || "#"} onClick={(e) => onNav(announcement.href, e)}>
            <span className="cnl-badge-dot" aria-hidden="true" />
            <span>{announcement.label}</span>
            <Icon name="chev" size={12} stroke={2} />
          </a>
        ) : null}
        <h1 className="cnl-title" aria-label={lines.join(" ")}>
          {lines.map((l, k) => (
            <span key={k} className="cnl-line" aria-hidden="true">
              <span className="cnl-line-in" data-line="">
                {l}
              </span>
            </span>
          ))}
        </h1>
        <p className="cnl-sub" data-intro="">
          {subtitle}
        </p>
        <div className="cnl-hero-cta" data-intro="">
          <Pill
            label={primary.label}
            href={primary.href}
            reduced={reduced}
            onClick={(e) => {
              onNav(primary.href, e)
            }}
          />
        </div>
      </div>
      <div className="cnl-hero-stage" data-hero-stage="">
        <Vista className="cnl-hero-vista" src={image} tones={tones} eager style={{ height: "clamp(460px, calc(" + height + " * 0.66), 860px)" }}>
          <HeroChat scenarios={scenarios} brand={brand} reduced={reduced} heroNote={heroNote} onNav={onNav} />
        </Vista>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ logos */

function Wordmark({ logo }: { logo: CnlLogo }) {
  const c = logo.color || "currentColor"
  if (logo.src) return <img className="cnl-logo-img" src={logo.src} alt={logo.name} loading="lazy" />
  switch (logo.style) {
    case "script":
      return (
        <span className="cnl-wm cnl-wm-script" style={{ color: c }}>
          {logo.name}
          <svg className="cnl-svg" width="74" height="10" viewBox="0 0 74 10" aria-hidden="true">
            <path d="M2 7c18-5 44-7 70-3" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
          </svg>
        </span>
      )
    case "badge":
      return (
        <span className="cnl-wm cnl-wm-badge" style={{ color: c }}>
          <i style={{ background: c }}>
            <svg className="cnl-svg" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <path d="M3 11 11 3M7 11l4-4" stroke="#fff" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </i>
          {logo.name.toUpperCase()}
        </span>
      )
    case "heavy":
      return (
        <span className="cnl-wm cnl-wm-heavy" style={{ color: logo.color }}>
          {logo.name}
        </span>
      )
    case "round":
      return (
        <span className="cnl-wm cnl-wm-round" style={{ color: c }}>
          {logo.name}
        </span>
      )
    case "mono":
      return (
        <span className="cnl-wm cnl-wm-mono" style={{ color: c }}>
          <svg className="cnl-svg" width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
            <path d="M10 1 19 10 10 19 1 10z" fill="none" stroke="currentColor" strokeWidth="2" />
            <path d="M10 6v8M6 10h8" stroke="currentColor" strokeWidth="2" />
          </svg>
          {logo.name.toUpperCase()}
        </span>
      )
    default:
      return (
        <span className="cnl-wm cnl-wm-serif" style={{ color: c }}>
          {logo.name}
        </span>
      )
  }
}

function Logos({ logos, label }: { logos: CnlLogo[]; label: string }) {
  return (
    <section className="cnl-logos" data-sec="checks" aria-label="Checks">
      {label ? (
        <p className="cnl-logos-label" data-reveal="">
          {label}
        </p>
      ) : null}
      <div className="cnl-marquee" data-reveal="">
        <ul className="cnl-track">
          {logos.concat(logos).map((l, k) => (
            <li key={k} className="cnl-logo" aria-hidden={k >= logos.length ? true : undefined} title={l.name}>
              <Wordmark logo={l} />
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ agent canvas */

function Canvas({ data, image, tones, reduced }: { data: CnlCanvas; image?: string; tones: string[]; reduced: boolean }) {
  const steps = data.steps
  const n = steps.length
  const uid = "cnl" + React.useId().replace(/[^a-zA-Z0-9]/g, "")
  const [active, setActive] = React.useState(0)
  const [pinned, setPinned] = React.useState(false)
  const sec = React.useRef(null as HTMLElement | null)
  const pin = React.useRef(null as HTMLDivElement | null)
  const bodyRef = React.useRef(null as HTMLDivElement | null)
  const trig = React.useRef(null as ScrollTrigger | null)
  const prevH = React.useRef(0)

  const [mode, setMode] = React.useState(0)

  useIso(() => {
    const s = sec.current
    const p = pin.current
    if (!s || !p) return
    const mm = gsap.matchMedia()
    mm.add("(min-width: 1024px)", () => {
      setPinned(true)
      const st = ScrollTrigger.create({
        trigger: s,
        start: "top top",
        end: () => "+=" + Math.round(window.innerHeight * n * 0.75),
        pin: p,
        anticipatePin: 1,
        onUpdate: (self: { progress: number }) => {
          const k = stepAt(self.progress, n)
          setActive((a) => (a === k ? a : k))
          s.style.setProperty("--cnl-sp", String(stepLocal(self.progress, n, k)))
        },
      })
      trig.current = st
      return () => {
        trig.current = null
        setPinned(false)
        s.style.removeProperty("--cnl-sp")
      }
    })
    return () => mm.revert()
  }, [n])

  // the card morphs between panels: height tweens, content re-enters
  useIso(() => {
    const b = bodyRef.current
    if (!b) return
    const h = b.offsetHeight
    const from = prevH.current
    prevH.current = h
    if (reduced || !from) return
    const ctx = gsap.context(() => {
      if (Math.abs(from - h) > 1) gsap.fromTo(b, { height: from }, { height: h, duration: 0.7, ease: "expo.inOut", clearProps: "height" })
      gsap.fromTo(b.querySelectorAll("[data-st]"), { autoAlpha: 0, y: 14, filter: "blur(6px)" }, { autoAlpha: 1, y: 0, filter: "blur(0px)", duration: 0.6, stagger: 0.045, delay: 0.1, ease: "power3.out", clearProps: "filter,transform,opacity,visibility" })
    }, b)
    return () => ctx.revert()
  }, [active])

  const choose = (k: number) => {
    const t = trig.current
    if (t) {
      const y = t.start + (t.end - t.start) * ((k + 0.12) / n)
      window.scrollTo({ top: y, behavior: reduced ? "auto" : "smooth" })
      return
    }
    setActive(k)
  }

  const tabs = [
    { label: "Photos", icon: "image" as CnlIconName, formats: "JPEG, PNG, WebP, BMP or TIFF", note: "Every check except movement can run on a photo." },
    { label: "Videos", icon: "chat" as CnlIconName, formats: "MP4, MOV, MKV, WebM, AVI or M4V", note: "The tool looks at sampled frames from the first two minutes, not at every frame." },
    { label: "Your file", icon: "shield" as CnlIconName, formats: "The size limit is shown before you upload", note: "Your file is deleted after the check. The result is deleted later, and the page tells you when." },
  ]
  const activeTab = tabs[mode] || tabs[0]
  const step = steps[active] || steps[0]
  const panel = step ? step.panel : "add"
  const heads = { add: "What you can add", checks: "Checks you can choose", results: "How the checks did in tests", decide: "Your decision" }
  const lines = splitTitle(data.heading || "")
  const rows = (items: CnlRow[]) =>
    items.map((r) => (
      <div key={r.title} className="cnl-row" data-st="">
        <div>
          <b>{r.title}</b>
          <span>{r.text}</span>
        </div>
      </div>
    ))

  let content: React.ReactNode = null
  if (panel === "add")
    content = (
      <>
        <div className="cnl-seg" role="tablist" aria-label="What you can add" style={{ "--cnl-i": mode } as React.CSSProperties} data-st="">
          {tabs.map((tb, k) => (
            <button
              key={tb.label}
              role="tab"
              aria-selected={k === mode}
              tabIndex={k === mode ? 0 : -1}
              onClick={() => setMode(k)}
              onKeyDown={(e) => {
                const j = nextIndex(mode, e.key, tabs.length)
                if (j !== mode) {
                  e.preventDefault()
                  setMode(j)
                  const sib = (e.currentTarget.parentElement as HTMLElement).children[j] as HTMLElement
                  sib.focus()
                }
              }}
            >
              <Icon name={tb.icon} size={13} />
              {tb.label}
            </button>
          ))}
        </div>
        <div className="cnl-lbl" data-st="">
          <b>{activeTab.label}</b>
          <span>{activeTab.formats}</span>
        </div>
        <p className="cnl-rule" data-st="">
          {activeTab.note}
        </p>
        <a className="cnl-run" data-st="" href="#workspace">
          Check a file
        </a>
      </>
    )
  else if (panel === "checks")
    content = (
      <>
        {rows(data.checks)}
        <p className="cnl-rule" data-st="">
          Each check gives its own result. There is no overall real or fake score.
        </p>
      </>
    )
  else if (panel === "results")
    content = (
      <>
        <ul className="cnl-feed" data-st="">
          {data.measured.map((m) => (
            <li key={m.name}>
              <b>{m.name}</b>
              <span>{m.text}</span>
              <em className="cnl-tag" data-o={m.weak ? "flagged" : "resolved"}>
                {m.result}
              </em>
            </li>
          ))}
        </ul>
        <p className="cnl-rule" data-st="">
          &ldquo;Right&rdquo; counts only files where the check gave an answer. The rest were unclear. Your own files can do worse than these test files.
        </p>
      </>
    )
  else
    content = (
      <>
        {rows(data.decisions)}
        <p className="cnl-rule" data-st="">
          The tool does not choose for you. Your answer and reason are printed in the PDF report.
        </p>
      </>
    )

  return (
    <>
      {data.heading ? (
        <section className="cnl-way">
          {data.kicker ? (
            <p className="cnl-kicker" data-reveal="">
              {data.kicker}
            </p>
          ) : null}
          <h2 className="cnl-h2" data-scrub="">
            {lines.map((l, k) => (
              <span key={k}>
                {splitWords(l).map((w, j) => (
                  <React.Fragment key={j}>
                    <span data-word="">{w}</span>{" "}
                  </React.Fragment>
                ))}
              </span>
            ))}
          </h2>
        </section>
      ) : null}
      <section ref={sec} className={"cnl-canvas" + (pinned ? " is-pinned" : "")} data-sec="product">
        <div ref={pin} className="cnl-canvas-pin">
          <div className="cnl-canvas-copy">
            <div className="cnl-canvas-name" data-reveal="">
              <span className="cnl-orb" aria-hidden="true" />
              <h3>{data.title}</h3>
            </div>
            <p className="cnl-canvas-text" data-reveal="">
              {data.text}
            </p>
            <ol className="cnl-steps" data-reveal="">
              {steps.map((st, k) => (
                <li key={st.title} className={k === active ? "is-on" : ""}>
                  <span className="cnl-step-bar" aria-hidden="true">
                    <i />
                  </span>
                  <button className="cnl-step-btn" aria-expanded={k === active} aria-controls={uid + "-app"} onClick={() => choose(k)}>
                    <span className="cnl-step-num">{String(k + 1).padStart(2, "0")}</span>
                    {st.title}
                  </button>
                  <div className="cnl-step-body">
                    <div>
                      <p>{st.text}</p>
                    </div>
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <Vista className="cnl-canvas-vista" src={image} tones={tones}>
            <div className="cnl-app" id={uid + "-app"} role="region" aria-label={data.title + ": " + heads[panel]}>
              <div className="cnl-app-head">
                <span className="cnl-orb is-sm" aria-hidden="true" />
                <span className="cnl-app-title" key={panel}>
                  {heads[panel]}
                </span>
                <span className="cnl-app-step">
                  {active + 1}/{n}
                </span>
              </div>
              <div className="cnl-app-body" ref={bodyRef}>
                {content}
              </div>
            </div>
          </Vista>
        </div>
      </section>
    </>
  )
}

/* ------------------------------------------------------------------ the call */

function SampleResult({ kicker, title, text, data, image, tones }: { kicker?: string; title: string; text?: string; data: CnlSampleCase; image?: string; tones: string[] }) {
  return (
    <section className="cnl-call" data-sec="demo">
      <div className="cnl-sec-head">
        {kicker ? (
          <p className="cnl-kicker" data-reveal="">
            {kicker}
          </p>
        ) : null}
        <h2 className="cnl-h2" data-reveal="">
          {splitTitle(title).map((l, k) => (
            <span key={k}>{l}</span>
          ))}
        </h2>
        {text ? (
          <p className="cnl-sec-text" data-reveal="">
            {text}
          </p>
        ) : null}
      </div>
      <Vista className="cnl-call-vista" src={image} tones={tones}>
        <div className="cnl-call-in">
          <figure className="cnl-player">
            <div className="cnl-proof" style={{ aspectRatio: data.width + " / " + data.height }}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={data.photo} alt="A coffee cup on a wooden table, with a copy of part of the cup in the corner" />
              {data.areas.map((a) => (
                <span
                  key={a.label}
                  style={{
                    left: (a.x / data.width) * 100 + "%",
                    top: (a.y / data.height) * 100 + "%",
                    width: (a.w / data.width) * 100 + "%",
                    height: (a.h / data.height) * 100 + "%",
                  }}
                >
                  <em>{a.label}</em>
                </span>
              ))}
            </div>
            <figcaption className="cnl-player-who">
              <b>{data.title}</b>
              <span>{data.truth}</span>
            </figcaption>
          </figure>
          <div className="cnl-mem">
            <h3>What each check said</h3>
            <ul className="cnl-said">
              {data.results.map((r) => (
                <li key={r.name} className={r.found ? "is-found" : ""}>
                  <b>{r.name}</b>
                  <em>{r.status}</em>
                  <span>{r.text}</span>
                </li>
              ))}
            </ul>
            <a className="cnl-run" href={data.href}>
              Open this sample
            </a>
          </div>
        </div>
      </Vista>
    </section>
  )
}

/* ------------------------------------------------------------------ stats */

function Stats({ kicker, title, items, reduced }: { kicker?: string; title?: string; items: CnlStat[]; reduced: boolean }) {
  const box = React.useRef(null as HTMLDivElement | null)
  const fmt = (s: CnlStat, v: number) => (s.prefix || "") + formatStat(v, s.decimals || 0) + (s.suffix || "")
  useIso(() => {
    const b = box.current
    if (!b || reduced) return
    const nums = Array.from(b.querySelectorAll("[data-num]")) as HTMLElement[]
    const ctx = gsap.context(() => {
      nums.forEach((el, k) => {
        const s = items[k]
        if (!s) return
        const o = { v: s.from != null ? s.from : 0 }
        el.textContent = fmt(s, o.v)
        gsap.to(o, {
          v: s.value,
          duration: 2.2,
          ease: "power3.out",
          delay: k * 0.12,
          onUpdate: () => {
            el.textContent = fmt(s, o.v)
          },
          scrollTrigger: { trigger: b, start: "top 80%", once: true },
        })
      })
    }, b)
    return () => ctx.revert()
  }, [JSON.stringify(items), reduced])
  return (
    <section className="cnl-stats" aria-label={kicker || "Numbers"}>
      <div className="cnl-stats-head">
        <div>
          {kicker ? (
            <p className="cnl-kicker" data-reveal="">
              {kicker}
            </p>
          ) : null}
          {title ? (
            <h2 className="cnl-h2" data-reveal="">
              {title}
            </h2>
          ) : null}
        </div>
      </div>
      <div className="cnl-stat-grid" ref={box}>
        {items.map((s, k) => (
          <div key={k} className="cnl-stat" data-reveal="">
            <small>{s.note || ""}</small>
            <b data-num="">{fmt(s, s.value)}</b>
            <span>{s.label}</span>
          </div>
        ))}
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ cta */

function Cta({ data, image, tones, onNav }: { data: NonNullable<CairnAgentsLandingProps["cta"]>; image?: string; tones: string[]; onNav?: (href: string | undefined, e?: React.MouseEvent) => void }) {
  const lines = splitTitle(data.title)
  return (
    <section className="cnl-cta" data-sec="talk">
      <Vista className="cnl-cta-vista" src={image} tones={tones}>
        <div className="cnl-cta-in">
          {data.kicker ? (
            <p className="cnl-kicker" data-reveal="">
              {data.kicker}
            </p>
          ) : null}
          <h2 className="cnl-h2" data-reveal="">
            {lines.map((l, k) => (
              <span key={k}>{l}</span>
            ))}
          </h2>
          {data.text ? (
            <p className="cnl-sec-text" data-reveal="">
              {data.text}
            </p>
          ) : null}
          <div style={{ display: "flex", gap: "12px", justifyContent: "center", flexWrap: "wrap", margin: "28px 0" }} data-reveal="">
            <a
              href="#workspace"
              onClick={(e) => onNav?.("#workspace", e)}
              className="cnl-pill cnl-pill-light"
              style={{
                textDecoration: "none",
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "14px 28px",
                borderRadius: 9999,
                fontWeight: 600,
                fontSize: 15,
                background: "var(--cnl-card-fg, #fff)",
                color: "var(--cnl-card-bg, #000)",
              }}
            >
              <Icon name="bolt" size={16} />
              Check a photo or video
            </a>
            <a
              href="/sample/edited-photo"
              className="cnl-pill"
              style={{
                textDecoration: "none",
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "14px 28px",
                borderRadius: 9999,
                fontWeight: 600,
                fontSize: 15,
                border: "1px solid rgba(255,255,255,0.25)",
                background: "rgba(11,11,12,.6)",
                color: "#fff",
              }}
            >
              Open sample case
            </a>
            <a
              href="https://github.com/Raghav-prog-max/Deep-Shield"
              target="_blank"
              rel="noopener noreferrer"
              className="cnl-pill"
              style={{
                textDecoration: "none",
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "14px 24px",
                borderRadius: 9999,
                fontSize: 14,
                border: "1px solid rgba(255,255,255,0.25)",
                background: "rgba(11,11,12,.6)",
                color: "#fff",
              }}
            >
              Source code
            </a>
          </div>
          {data.assurances && data.assurances.length ? (
            <ul className="cnl-assure">
              {data.assurances.map((a) => (
                <li key={a}>
                  <Icon name="shield" size={12} />
                  {a}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      </Vista>
    </section>
  )
}

/* ------------------------------------------------------------------ footer */

function Footer({ brand, logo, data, onNav }: { brand: string; logo?: React.ReactNode; data: NonNullable<CairnAgentsLandingProps["footer"]>; onNav: (href: string | undefined, e?: React.MouseEvent) => void }) {
  return (
    <footer className="cnl-foot" data-sec="company">
      <div className="cnl-foot-top">
        <div className="cnl-foot-brand">
          <span className="cnl-brand">
            {logo || <Mark />}
            <span>{brand}</span>
          </span>
          {data.tagline ? <p>{data.tagline}</p> : null}
        </div>
        {(data.columns || []).map((c) => (
          <div key={c.title} className="cnl-foot-col">
            <h4>{c.title}</h4>
            <ul>
              {c.links.map((l) => (
                <li key={l.label}>
                  <a href={l.href || "#workspace"} onClick={(e) => onNav(l.href || "#workspace", e)}>
                    {l.label}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <div className="cnl-foot-word" aria-hidden="true">
        <span data-foot-word="">{brand}</span>
      </div>
      <div className="cnl-foot-bottom">
        <span>
          © {new Date().getFullYear()} {brand}
          {data.note ? " · " + data.note : ""}
        </span>
      </div>
    </footer>
  )
}

/* ------------------------------------------------------------------ page */

export default function CairnAgentsLanding({
  brand = "Deep Shield",
  logo,
  nav = DEFAULT_NAV,
  login = null,
  action = { label: "Check a file", href: "#workspace" },
  announcement = { label: "Open a sample case", href: "/sample/edited-photo" },
  title = "Evidence for\nhuman decisions",
  subtitle = "See what was changed in a photo, and where. Deep Shield runs separate checks, shows the evidence, and says when each check can be wrong.",
  primaryAction = { label: "Check a photo or video", href: "#workspace" },
  scenarios = DEFAULT_SCENARIOS,
  heroNote = "Saved sample results",
  logosLabel = "Separate checks, and a person who decides",
  logos = DEFAULT_LOGOS as CnlLogo[],
  canvas = DEFAULT_CANVAS as CnlCanvas,
  sample = DEFAULT_SAMPLE,
  stats = DEFAULT_STATS,
  cta = DEFAULT_CTA,
  footer = DEFAULT_FOOTER,
  images,
  palette = "fog",
  scheme = "auto",
  onSchemeChange,
  height = "100svh",
  className,
  style,
}: CairnAgentsLandingProps) {
  const pal = resolvePalette(palette)
  const img = { ...DEFAULT_IMAGES, ...(images || {}) }
  const reduced = useReduced()
  const rootRef = React.useRef(null as HTMLDivElement | null)

  // The script in app/layout.tsx puts the saved theme on <html> before the first paint. Reading it through
  // useSyncExternalStore keeps the server and browser HTML the same while React starts.
  const currentScheme = React.useSyncExternalStore<"light" | "dark">(
    watchScheme,
    () => (scheme === "light" || scheme === "dark" ? scheme : document.documentElement.dataset.scheme === "light" ? "light" : "dark"),
    () => (scheme === "light" ? "light" : "dark"),
  )

  React.useEffect(() => {
    if (typeof window === "undefined") return
    document.documentElement.classList.toggle("dark", currentScheme === "dark")
    const metaTheme = document.querySelector('meta[name="theme-color"]')
    if (metaTheme) {
      metaTheme.setAttribute("content", currentScheme === "dark" ? pal.night : pal.bg)
    }
    document.body.style.backgroundColor = currentScheme === "dark" ? pal.night : pal.bg
  }, [currentScheme, pal.night, pal.bg])

  const toggleScheme = React.useCallback(() => {
    const next = document.documentElement.dataset.scheme === "light" ? "dark" : "light"
    document.documentElement.dataset.scheme = next
    try {
      localStorage.setItem("cairn-theme", next)
    } catch (e) {}
    onSchemeChange?.(next)
  }, [onSchemeChange])

  const go = React.useCallback(
    (href: string | undefined, e?: React.MouseEvent) => {
      if (!href || href.charAt(0) !== "#") return
      const root = rootRef.current
      const el =
        (root && (root.querySelector('[data-sec="' + href.slice(1) + '"]') as HTMLElement | null)) ||
        (typeof document !== "undefined" ? document.getElementById(href.slice(1)) : null)
      if (!el) return
      if (e) e.preventDefault()
      el.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" })
    },
    [reduced],
  )

  useIso(() => {
    const r = rootRef.current
    if (!r) return
    const absTop = (el: HTMLElement) => {
      let y = 0
      let n: HTMLElement | null = el
      while (n) {
        y += n.offsetTop
        n = n.offsetParent as HTMLElement | null
      }
      return y
    }
    const ctx = gsap.context(() => {
      const mm = gsap.matchMedia()
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        const q = gsap.utils.selector(r)
        // the intro: masked headline lines rise, the window lifts into place
        const intro = gsap.timeline({ defaults: { ease: "expo.out" } })
        intro
          .from(q(".cnl-nav"), { y: -24, autoAlpha: 0, duration: 1, clearProps: "transform,opacity,visibility" })
          .from(q("[data-line]"), { yPercent: 115, rotate: 2.5, duration: 1.3, stagger: 0.1 }, 0.1)
          .from(q(".cnl-hero-copy [data-intro]"), { y: 18, autoAlpha: 0, duration: 1.1, stagger: 0.08 }, 0.3)
          .from(q("[data-hero-stage]"), { y: 110, autoAlpha: 0, scale: 0.94, duration: 1.6 }, 0.35)

        // the hero window opens to full bleed as you scroll to it
        const hv = r.querySelector(".cnl-hero-vista") as HTMLElement | null
        if (hv) {
          const st = { start: 0, end: () => Math.max(220, absTop(hv) - window.innerHeight * 0.08), scrub: 0.6 }
          gsap.to(hv, { "--cnl-in": "0px", "--cnl-r": "0px", ease: "none", scrollTrigger: st })
          gsap.fromTo(hv.querySelector("[data-vista-media]"), { scale: 1.16 }, { scale: 1, ease: "none", scrollTrigger: st })
          gsap.to(hv.querySelector("[data-chat]"), { y: -50, ease: "none", scrollTrigger: { trigger: hv, start: "top 40%", end: "bottom top", scrub: true } })
          // a little depth under the pointer
          const drift = hv.querySelector("[data-vista-drift]")
          const xTo = gsap.quickTo(drift, "x", { duration: 1.2, ease: "power3.out" })
          const yTo = gsap.quickTo(drift, "y", { duration: 1.2, ease: "power3.out" })
          const bubbles = Array.from(hv.querySelectorAll("[data-depth]")) as HTMLElement[]
          const move = (e: PointerEvent) => {
            if (e.pointerType !== "mouse") return
            const b = hv.getBoundingClientRect()
            const nx = (e.clientX - b.left) / b.width - 0.5
            const ny = (e.clientY - b.top) / b.height - 0.5
            xTo(nx * -26)
            yTo(ny * -16)
            bubbles.forEach((el) => {
              const d = Number(el.dataset.depth || 1)
              gsap.to(el, { xPercent: nx * d * 3, yPercent: ny * d * 4, duration: 1, ease: "power3.out", overwrite: "auto" })
            })
          }
          hv.addEventListener("pointermove", move)
          return () => hv.removeEventListener("pointermove", move)
        }
      })
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        // every other window opens out of a smaller frame and drifts as it passes
        ;(Array.from(r.querySelectorAll(".cnl-vista")) as HTMLElement[])
          .filter((v) => !v.classList.contains("cnl-hero-vista"))
          .forEach((v) => {
            const pc = v.closest(".cnl-canvas-pin") as HTMLElement | null
            const big = v.classList.contains("cnl-cta-vista")
            gsap.fromTo(
              v,
              { clipPath: big ? "inset(12% 9% 12% 9% round 40px)" : "inset(7% 5% 7% 5% round 28px)" },
              { clipPath: "inset(0% 0% 0% 0% round 14px)", ease: "none", scrollTrigger: { trigger: v, start: "top 96%", end: big ? "top 25%" : "top 45%", scrub: 0.5, pinnedContainer: pc || undefined } },
            )
            gsap.fromTo(v.querySelector("[data-vista-media]"), { yPercent: -6 }, { yPercent: 6, ease: "none", scrollTrigger: { trigger: v, start: "top bottom", end: "bottom top", scrub: true, pinnedContainer: pc || undefined } })
          })

        // section headings brighten word by word as they scroll in
        ;(Array.from(r.querySelectorAll("[data-scrub]")) as HTMLElement[]).forEach((h) => {
          gsap.fromTo(h.querySelectorAll("[data-word]"), { opacity: 0.45 }, { opacity: 1, stagger: 0.12, ease: "none", scrollTrigger: { trigger: h, start: "top 85%", end: "top 40%", scrub: true } })
        })

        // everything else rises in once
        const items = Array.from(r.querySelectorAll("[data-reveal]")) as HTMLElement[]
        gsap.set(items, { autoAlpha: 0, y: 28 })
        ScrollTrigger.batch(items, {
          start: "top 90%",
          once: true,
          onEnter: (b: Element[]) => gsap.to(b, { autoAlpha: 1, y: 0, duration: 1.1, ease: "expo.out", stagger: 0.08, overwrite: true }),
        })

        const fw = r.querySelector("[data-foot-word]")
        if (fw) gsap.fromTo(fw, { yPercent: 70 }, { yPercent: 0, ease: "none", scrollTrigger: { trigger: fw.parentElement, start: "top bottom", end: "bottom bottom", scrub: true } })
      })
    }, r)
    const raf = requestAnimationFrame(() => ScrollTrigger.refresh())
    const onLoad = () => ScrollTrigger.refresh()
    window.addEventListener("load", onLoad)
    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener("load", onLoad)
      ctx.revert()
    }
  }, [])

  const vars = {
    "--cnl-day": pal.bg,
    "--cnl-night-bg": pal.night,
    "--cnl-accent": pal.accent,
    "--cnl-agent": pal.agent,
    ...(style || {}),
  } as React.CSSProperties

  return (
    <div ref={rootRef} className={"cnl-root" + (className ? " " + className : "")} data-scheme={currentScheme} style={vars}>
      <style>{CNL_CSS}</style>
      <Nav
        brand={brand}
        logo={logo}
        nav={nav}
        login={login}
        action={action}
        scheme={currentScheme}
        onToggleScheme={toggleScheme}
        onNav={go}
        reduced={reduced}
      />
      <main>
        <Hero
          announcement={announcement}
          title={title}
          subtitle={subtitle}
          primary={primaryAction}
          image={img.hero}
          tones={pal.ridges}
          height={height}
          scenarios={scenarios.length ? scenarios : DEFAULT_SCENARIOS}
          brand={brand}
          reduced={reduced}
          heroNote={heroNote}
          onNav={go}
        />
        {logos && logos.length ? <Logos logos={logos} label={logosLabel} /> : null}
        {canvas && canvas.steps.length ? <Canvas data={canvas} image={img.canvas} tones={pal.ridges} reduced={reduced} /> : null}
        {sample ? <SampleResult {...sample} image={img.call} tones={pal.ridges} /> : null}
        {stats && stats.items.length ? <Stats kicker={stats.kicker} title={stats.title} items={stats.items} reduced={reduced} /> : null}
        {cta ? <Cta data={cta} image={img.cta} tones={pal.ridges} onNav={go} /> : null}
      </main>
      {footer ? <Footer brand={brand} logo={logo} data={footer} onNav={go} /> : null}
    </div>
  )
}
