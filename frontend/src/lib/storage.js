// Session history lives in the browser. Server-side retrieval is in-memory and per
// process, so this is what survives a page reload. Every read/write is guarded: a private
// window or blocked storage must not break the app.
const KEY = "contract-advisor:v1";

export function loadState() {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return { sessions: [], activeKey: null };
    const parsed = JSON.parse(raw);
    const sessions = (Array.isArray(parsed.sessions) ? parsed.sessions : []).map(
      (s) => ({ ...s, messages: (s.messages || []).map(sanitizeMessage) })
    );
    return { sessions, activeKey: parsed.activeKey ?? null };
  } catch {
    return { sessions: [], activeKey: null };
  }
}

// A message saved mid-stream would otherwise restore with streaming:true forever (a
// stuck caret / "thinking…" that never resolves). Clear the flag on load; if the stream
// was interrupted before any content arrived, leave a note instead of an empty bubble.
function sanitizeMessage(m) {
  if (!m.streaming) return m;
  const { streaming, ...rest } = m;
  return { ...rest, content: m.content || "⚠️ (interrupted — ask again)" };
}

export function saveState({ sessions, activeKey }) {
  try {
    localStorage.setItem(KEY, JSON.stringify({ sessions, activeKey }));
  } catch {
    /* storage unavailable (private window, quota) -- history just won't persist */
  }
}

export function newClientId() {
  try {
    return crypto.randomUUID();
  } catch {
    return `s_${Date.now()}_${Math.random().toString(16).slice(2)}`;
  }
}
