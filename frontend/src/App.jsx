import { useEffect, useRef, useState } from "react";
import Dropzone from "react-dropzone";
import "./App.css";
import Navbar from "./components/nav-bar";

// Backend base URL. Override at build time with VITE_API_BASE for a deployed backend.
const API = import.meta.env.VITE_API_BASE || "http://localhost:5000";

const now = () =>
  new Date().toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "numeric",
  });

function ChatMessage({ role, content, time, streaming }) {
  const isUser = role === "user";
  return (
    <div className={`message-row ${isUser ? "from-user" : "from-bot"}`}>
      <div className={`bubble ${isUser ? "bubble-user" : "bubble-bot"}`}>
        <div className="bubble-role">{isUser ? "You" : "Contract Advisor"}</div>
        <p className="bubble-text">
          {content}
          {streaming && <span className="caret">▋</span>}
        </p>
        {time && <small className="bubble-time">{time}</small>}
      </div>
    </div>
  );
}

function Sidebar({ files, onAdd, onRemove, onIndex, session, onReset, status }) {
  const busy = status === "indexing";
  return (
    <aside className="sidebar">
      <h2>Document</h2>

      {!session ? (
        <>
          <Dropzone onDrop={onAdd} disabled={busy}>
            {({ getRootProps, getInputProps }) => (
              <div {...getRootProps()} className="dropzone">
                <input {...getInputProps()} />
                <p>Drag &amp; drop a contract here, or click to choose</p>
                <small>PDF, DOCX, TXT or EPUB</small>
              </div>
            )}
          </Dropzone>

          {files.length > 0 && (
            <ul className="file-list">
              {files.map((file, i) => (
                <li key={i}>
                  <span className="file-name">{file.name}</span>
                  <button className="link-btn" onClick={() => onRemove(i)} disabled={busy}>
                    remove
                  </button>
                </li>
              ))}
            </ul>
          )}

          <button
            className="primary-btn"
            onClick={onIndex}
            disabled={files.length === 0 || busy}
          >
            {busy ? "Indexing…" : "Index & start chat"}
          </button>
        </>
      ) : (
        <div className="session-box">
          <p className="session-label">Indexed &amp; ready:</p>
          <ul className="file-list">
            {session.files.map((name, i) => (
              <li key={i}>
                <span className="file-name">{name}</span>
              </li>
            ))}
          </ul>
          <button className="link-btn" onClick={onReset}>
            Start over with a new document
          </button>
        </div>
      )}
    </aside>
  );
}

export default function App() {
  const [files, setFiles] = useState([]);
  const [session, setSession] = useState(null); // {session_id, files}
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [status, setStatus] = useState("idle"); // idle | indexing | ready | streaming
  const [error, setError] = useState("");
  const panelRef = useRef(null);

  useEffect(() => {
    // Keep the newest message in view as tokens stream in.
    const el = panelRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const addFiles = (accepted) => setFiles((prev) => [...prev, ...accepted]);
  const removeFile = (index) =>
    setFiles((prev) => prev.filter((_, i) => i !== index));

  const resetSession = () => {
    setSession(null);
    setMessages([]);
    setFiles([]);
    setError("");
    setStatus("idle");
  };

  const indexDocument = async () => {
    setError("");
    setStatus("indexing");
    try {
      const form = new FormData();
      files.forEach((file) => form.append("files", file));
      const res = await fetch(`${API}/api/sessions`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "indexing failed");
      setSession(data);
      setMessages([
        {
          role: "assistant",
          content: `Indexed ${data.files.join(", ")}. Ask me anything about it.`,
          time: now(),
        },
      ]);
      setStatus("ready");
    } catch (err) {
      setError(err.message);
      setStatus("idle");
    }
  };

  const sendMessage = async () => {
    const question = input.trim();
    if (!question || !session || status === "streaming") return;

    setError("");
    setInput("");
    setStatus("streaming");

    // Append the user turn and an empty assistant turn we'll stream into.
    setMessages((prev) => [
      ...prev,
      { role: "user", content: question, time: now() },
      { role: "assistant", content: "", time: now(), streaming: true },
    ]);

    const appendToLast = (text) =>
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        copy[copy.length - 1] = { ...last, content: last.content + text };
        return copy;
      });

    const finishLast = (patch) =>
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        copy[copy.length - 1] = { ...last, streaming: false, ...patch };
        return copy;
      });

    try {
      const res = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: session.session_id, question }),
      });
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

          if (evt.type === "token") {
            appendToLast(evt.data);
          } else if (evt.type === "done") {
            finishLast({ sources: evt.sources });
          } else if (evt.type === "error") {
            finishLast({
              content: `⚠️ ${evt.message}`,
            });
            setError(evt.message);
          }
        }
      }
    } catch (err) {
      finishLast({ content: `⚠️ ${err.message}` });
      setError(err.message);
    } finally {
      setStatus((s) => (s === "streaming" ? "ready" : s));
    }
  };

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="app">
      <Navbar />
      <div className="layout">
        <Sidebar
          files={files}
          onAdd={addFiles}
          onRemove={removeFile}
          onIndex={indexDocument}
          session={session}
          onReset={resetSession}
          status={status}
        />

        <main className="chat">
          <div className="chat-panel" ref={panelRef}>
            {messages.length === 0 && (
              <div className="empty-hint">
                Upload a contract on the left to begin.
              </div>
            )}
            {messages.map((msg, i) => (
              <ChatMessage key={i} {...msg} />
            ))}
          </div>

          {error && <div className="error-banner">{error}</div>}

          <div className="composer">
            <input
              className="composer-input"
              type="text"
              placeholder={
                session ? "Ask a question about the contract…" : "Index a document first"
              }
              value={input}
              disabled={!session || status === "streaming"}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
            />
            <button
              className="primary-btn"
              onClick={sendMessage}
              disabled={!session || status === "streaming" || !input.trim()}
            >
              {status === "streaming" ? "…" : "Ask"}
            </button>
          </div>
        </main>
      </div>
    </div>
  );
}
