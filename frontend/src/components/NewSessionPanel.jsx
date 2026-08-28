import Dropzone from "react-dropzone";

function prettySize(bytes) {
  if (!bytes && bytes !== 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function NewSessionPanel({
  documents,
  loadingDocs,
  onPickDocument,
  onUpload,
  busy,
  busyLabel,
  error,
  canCancel,
  onCancel,
}) {
  return (
    <main className="newsession">
      <div className="newsession-head">
        <h2>New chat</h2>
        {canCancel && (
          <button className="link-btn" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
        )}
      </div>

      {busy ? (
        <div className="indexing">
          <span className="spinner" />
          <span>{busyLabel || "Indexing…"}</span>
        </div>
      ) : (
        <div className="newsession-body">
          <section className="ingest-section">
            <h3>From the library</h3>
            <p className="section-hint">Documents already in the project’s <code>data/</code>.</p>
            {loadingDocs ? (
              <p className="section-hint">Loading…</p>
            ) : documents.length === 0 ? (
              <p className="section-hint">No documents found under data/.</p>
            ) : (
              <ul className="doc-list">
                {documents.map((doc) => (
                  <li key={doc.id}>
                    <button className="doc-btn" onClick={() => onPickDocument(doc)}>
                      <span className="doc-name">{doc.name}</span>
                      <span className="doc-meta">
                        {doc.relpath} · {prettySize(doc.size)}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <div className="ingest-or">or</div>

          <section className="ingest-section">
            <h3>Upload</h3>
            <Dropzone onDrop={(accepted) => accepted.length && onUpload(accepted)}>
              {({ getRootProps, getInputProps }) => (
                <div {...getRootProps()} className="dropzone">
                  <input {...getInputProps()} />
                  <p>Drag &amp; drop a contract here, or click to choose</p>
                  <small>PDF, DOCX, TXT or EPUB</small>
                </div>
              )}
            </Dropzone>
          </section>
        </div>
      )}

      {error && <div className="error-banner">{error}</div>}
    </main>
  );
}
