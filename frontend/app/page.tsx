import CairnAgentsLanding from "@/components/ui/cairn-agents-landing";
import ReviewFlow from "@/components/review/ReviewFlow";
import styles from "@/components/page.module.css";

export default function Home() {
  return (
    <>
      <CairnAgentsLanding />
      <section id="workspace" className={`ds ${styles.embedded}`}><ReviewFlow /></section>
    </>
  );
}
