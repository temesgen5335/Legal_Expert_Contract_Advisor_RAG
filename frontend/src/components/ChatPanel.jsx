import { useEffect, useRef, useState } from "react";
import MessageBubble from "./MessageBubble";

export default function ChatPanel({ session, streaming, error, onSend, onReopen }) {
  const [input, setInput] = useState("");
  const panelRef = useRef(null);

  useEffect(() => {
    const el = panelRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [session?.messages]);

  if (!session) return null;

  const submit = () => {
    const text = input.trim();
    if (!text || streaming) return;
    setInput("");
    onSend(text);
  };

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <main className="chat">
      <header className="chat-header">
        <h2 className="chat-title">{session.title}</h2>
        <span className="chat-sub">{session.files.join(", ")}</span>
      </header>

      {session.needsReopen && (
        <div className="reopen-banner">
          {session.source?.kind === "server" ? (
            <>
              This session was dropped by the server (likely a restart).{" "}
              <button className="link-btn" onClick={() => onReopen(session.clientId)}>
                Reopen
              </button>{" "}
              to re-index and keep chatting.
            </>
          ) : (
            <>This uploaded session was dropped by the server. Start a new chat and
            re-upload the document to continue.</>
          )}
        </div>
      )}

      <div className="chat-panel" ref={panelRef}>
        {session.messages.map((msg, i) => (
          <MessageBubble key={i} message={msg} />
        ))}
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="composer">
        <input
          className="composer-input"
          type="text"
          placeholder={
            session.needsReopen
              ? "Reopen the session to continue…"
              : "Ask a question about the contract…"
          }
          value={input}
          disabled={streaming || session.needsReopen}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
        />
        <button
          className="primary-btn"
          onClick={submit}
          disabled={streaming || session.needsReopen || !input.trim()}
        >
          {streaming ? "…" : "Ask"}
        </button>
      </div>
    </main>
  );
}
