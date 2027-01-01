"use client";

import styles from "./page.module.css";

/** Saves the choice under the landing page's key, so both pages always use the same theme. */
function switchTheme() {
  const root = document.documentElement;
  const next = root.dataset.scheme === "light" ? "dark" : "light";
  root.dataset.scheme = next;
  document.body.style.backgroundColor = "";
  try { localStorage.setItem("cairn-theme", next); } catch { /* private window: the choice lasts for this page only */ }
}

const line = { width: 15, height: 15, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round" } as const;

export default function ThemeButton() {
  return (
    <button type="button" className={styles.theme} onClick={switchTheme} aria-label="Switch between light and dark theme">
      <svg {...line} className={styles.sun} aria-hidden="true"><circle cx="12" cy="12" r="4.5" /><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" /></svg>
      <svg {...line} className={styles.moon} aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" /></svg>
    </button>
  );
}
