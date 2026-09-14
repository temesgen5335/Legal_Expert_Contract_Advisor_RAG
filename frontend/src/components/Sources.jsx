// Collapsible list of the clauses the retriever surfaced for an answer. Closes the gap
// where the backend returned sources but the UI never showed them.
function basename(path) {
  if (!path) return "source";
  return String(path).split(/[/\\]/).pop();
}

export default function Sources({ sources }) {
  if (!sources || sources.length === 0) return null;
  return (
    <details className="sources">
      <summary>Sources ({sources.length})</summary>
      <ol className="sources-list">
        {sources.map((src, i) => (
          <li key={i} className="source-item">
            {src.metadata?.source && (
              <span className="source-origin">{basename(src.metadata.source)}</span>
            )}
            <span className="source-snippet">{src.snippet}</span>
          </li>
        ))}
      </ol>
    </details>
  );
}
