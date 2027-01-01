import { Button, Status } from "@/components/base";
import { formatScore, type Check } from "@/lib/result";
import styles from "./result.module.css";

export default function CheckList({ checks, selected, showLabel, canShow, onShow }: {
  checks: Check[];
  selected: string | null;
  showLabel: string;
  canShow: (check: Check) => boolean;
  onShow: (task: string) => void;
}) {
  return (
    <ul className={styles.checks}>
      {checks.map((check) => (
        <li key={check.task} id={`check-${check.task}`} tabIndex={-1} className={check.task === selected ? styles.chosen : undefined}>
          <div className={styles.checkHead}><h3>{check.name}</h3><Status tone={check.wording.tone}>{check.wording.status}</Status></div>
          <p>{check.wording.text}{check.task === "synthetic_image" && check.wording.tone === "flag" && " This result is about the whole picture, not one area."}</p>
          {check.task === "copy_move" && check.areas.length > 0 && <p>The marked areas match each other. The tool cannot tell which one is the original.</p>}
          {check.score && (
            <p className={styles.small}>
              Score {formatScore(check.score.value)}. It counts as found from {check.score.high}, and as nothing found up to {check.score.low}. This is not the chance that the file is fake.
            </p>
          )}
          {check.wording.status !== "Did not run" && <p className={styles.small}><strong>Can be wrong when</strong> {check.wrongWhen}</p>}
          {canShow(check) && <Button kind="second" aria-pressed={check.task === selected} onClick={() => onShow(check.task)}>{showLabel}</Button>}
        </li>
      ))}
    </ul>
  );
}
