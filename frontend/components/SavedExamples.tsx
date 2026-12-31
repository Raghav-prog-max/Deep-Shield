import { SAVED_EXAMPLES, exampleImageUrl, type SavedExample } from "@/lib/examples";

export default function SavedExamples({ selectedId, onSelect }: {
  selectedId?: string;
  onSelect: (example: SavedExample) => void;
}) {
  return (
    <div className="example-list">
      {SAVED_EXAMPLES.map((example) => (
        <button
          type="button"
          key={example.id}
          className={`example-card ${selectedId === example.id ? "active" : ""}`}
          aria-pressed={selectedId === example.id}
          onClick={() => onSelect(example)}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={exampleImageUrl(example.id)} alt="" />
          <span className="example-tag">SAVED EXAMPLE</span>
          <strong>{example.title}</strong>
          <span>{example.truth}</span>
          <span className="example-outcome">{example.outcome}</span>
        </button>
      ))}
    </div>
  );
}
