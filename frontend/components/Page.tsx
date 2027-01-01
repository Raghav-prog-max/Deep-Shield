import type { ReactNode } from "react";
import styles from "./page.module.css";

/** The header and page frame that every screen shares. */
export default function Page({ children }: { children: ReactNode }) {
  return (
    <div className={`ds ${styles.page}`}>
      <a className={styles.skip} href="#main">Skip to content</a>
      <header className={styles.header}>
        <a className={styles.brand} href="/">Deep Shield</a>
        <nav aria-label="Main">
          <a href="/review">Check a file</a>
          <a href="/sample/edited-photo">Sample case</a>
        </nav>
      </header>
      <main id="main" className={styles.main}>{children}</main>
    </div>
  );
}
