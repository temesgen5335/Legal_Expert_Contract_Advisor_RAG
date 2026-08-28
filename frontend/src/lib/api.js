// Thin wrappers over the Flask API. The backend base URL is overridable at build time
// with VITE_API_BASE (e.g. a deployed backend); it defaults to the local dev server.
const API = import.meta.env.VITE_API_BASE || "http://localhost:5000";

export async function listDocuments() {
  const res = await fetch(`${API}/api/documents`);
  if (!res.ok) throw new Error(`could not list documents (${res.status})`);
  return (await res.json()).documents;
}

// Create a session from EITHER server-side document ids (from listDocuments) OR uploaded
// File objects. Accepts `documentId` (one) or `documentIds` (many). Returns
// { session_id, files, title }.
export async function createSession({ documentId, documentIds, files }) {
  const form = new FormData();
  const ids = documentIds || (documentId ? [documentId] : []);
  ids.forEach((id) => form.append("document", id));
  if (files) files.forEach((file) => form.append("files", file));

  const res = await fetch(`${API}/api/sessions`, { method: "POST", body: form });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `could not create session (${res.status})`);
  return data;
}

// Stream an answer over SSE. Calls onToken(text) for each token and resolves with
// { answer, sources } on completion. Throws Error with .code === 404 if the server no
// longer has the session (e.g. after a restart), so the caller can offer to reopen it.
export async function streamChat({ sessionId, question, onToken }) {
  const res = await fetch(`${API}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, question }),
  });

  if (res.status === 404) {
    const err = new Error("this session is no longer available on the server");
    err.code = 404;
    throw err;
  }
  if (!res.ok || !res.body) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || `request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep;
    while ((sep = buffer.indexOf("\n\n")) >= 0) {
      const raw = buffer.slice(0, sep).trim();
      buffer = buffer.slice(sep + 2);
      if (!raw.startsWith("data: ")) continue;
      const evt = JSON.parse(raw.slice(6));

      if (evt.type === "token") onToken(evt.data);
      else if (evt.type === "done") return { answer: evt.answer, sources: evt.sources };
      else if (evt.type === "error") throw new Error(evt.message);
    }
  }
  return { answer: "", sources: [] };
}
