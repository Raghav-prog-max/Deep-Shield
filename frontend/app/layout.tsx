import type { Metadata } from "next";
import "./globals.css";
import "./tokens.css";

export const metadata: Metadata = {
  title: "Deep Shield: see what was changed in a photo, and where",
  description: "Checks a photo or video for signs of editing and shows the evidence, so a person can decide.",
};

// Runs before the first paint so the page does not flash the wrong theme.
// It follows the same saved choice and the same rule as the landing page.
const SET_THEME = `try{var t=localStorage.getItem("cairn-theme");
document.documentElement.dataset.scheme=t==="light"||t==="dark"?t:matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"}catch(e){}`;

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: SET_THEME }} /></head>
      <body>{children}</body>
    </html>
  );
}
