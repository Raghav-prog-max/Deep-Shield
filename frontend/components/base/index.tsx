import type { ButtonHTMLAttributes, ReactNode } from "react";
import type { Tone } from "@/lib/wording";
import styles from "./base.module.css";

type Kind = "main" | "second";
const buttonClass = (kind: Kind) => `${styles.button} ${kind === "second" ? styles.second : ""}`;

export function Button({ kind = "main", type = "button", ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { kind?: Kind }) {
  return <button {...rest} type={type} className={buttonClass(kind)} />;
}

export function ButtonLink({ kind = "main", href, children }: { kind?: Kind; href: string; children: ReactNode }) {
  return <a href={href} className={buttonClass(kind)}>{children}</a>;
}

/** Colour always comes with a word, so the meaning does not depend on seeing the colour. */
export function Status({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`${styles.status} ${styles[tone]}`}>{children}</span>;
}

/** "alert" is read out at once. Use it only for something the person must fix. */
export function Notice({ tone = "none", alert = false, children }: { tone?: Tone; alert?: boolean; children: ReactNode }) {
  return <div role={alert ? "alert" : "status"} className={`${styles.notice} ${styles[tone]}`}><p>{children}</p></div>;
}

export function Details({ title, children }: { title: string; children: ReactNode }) {
  return <details className={styles.details}><summary>{title}</summary>{children}</details>;
}
