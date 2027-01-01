import type { ReactNode } from "react";
import { ButtonLink } from "@/components/base";
import ThemeButton from "./ThemeButton";
import styles from "./page.module.css";

/** The header and page frame that every app screen shares. */
export default function Page({ children }: { children: ReactNode }) {
  return (
    <div className={`ds ${styles.page}`}>
      <a className={styles.skip} href="#main">Skip to content</a>
      <header className={styles.header}>
        <div className={styles.bar}>
          <a className={styles.brand} href="/"><span className={styles.mark} aria-hidden="true" /><span>Deep Shield</span></a>
          <a className={styles.link} href="/sample/edited-photo">Sample case</a>
          <ThemeButton />
          <ButtonLink href="/review">Check a file</ButtonLink>
        </div>
      </header>
      <main id="main" className={styles.main}>{children}</main>
    </div>
  );
}
