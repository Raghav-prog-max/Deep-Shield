import type { Metadata } from "next";
import { Archivo } from "next/font/google";
import "./globals.css";
import "./tokens.css";

const archivo = Archivo({ subsets: ["latin"], variable: "--font-archivo" });

export const metadata: Metadata = {
  title: "Deep Shield: see what was changed in a photo, and where",
  description: "Checks a photo or video for signs of editing and shows the evidence, so a person can decide.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en" className={archivo.variable}><body>{children}</body></html>;
}
