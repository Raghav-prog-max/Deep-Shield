"use client";

import { useEffect, useState } from "react";
import { Notice } from "@/components/base";
import ResultScreen from "@/components/result/ResultScreen";
import { SAVED_EXAMPLES, exampleEvidenceUrl, exampleImageUrl, exampleReportUrl, loadExample, type SavedExample } from "@/lib/examples";
import type { IntelligenceResult } from "@/lib/types";
import styles from "./sample.module.css";

export default function SampleCase({ example }: { example: SavedExample }) {
  const [result, setResult] = useState<IntelligenceResult | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    loadExample(example.id).then((job) => setResult(job.result)).catch(() => setFailed(true));
  }, [example.id]);

  return (
    <>
      <div className={styles.intro}>
        <div>
          <h1>Sample case: {example.title.toLowerCase()}</h1>
          <p>This is a saved result from a real check. <strong>The truth:</strong> {example.truth} <strong>How the tool did:</strong> {example.outcome}</p>
        </div>
        <nav aria-label="Sample cases">
          {SAVED_EXAMPLES.map((item) => (
            <a key={item.id} href={`/sample/${item.id}`} aria-current={item.id === example.id ? "page" : undefined}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={exampleImageUrl(item.id)} alt="" />{item.title}
            </a>
          ))}
        </nav>
      </div>
      {failed && <Notice tone="flag" alert>The sample did not load. Reload the page to try again.</Notice>}
      {!failed && !result && <Notice>Opening the sample case.</Notice>}
      {result && (
        <ResultScreen result={result} jobId={null} mediaUrl={exampleImageUrl(example.id)} pdfUrl={exampleReportUrl(example.id)}
          fileUrl={(module, path) => exampleEvidenceUrl(example.id, module, path)} />
      )}
    </>
  );
}
