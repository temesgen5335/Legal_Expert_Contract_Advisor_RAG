import { useEffect, useState } from "react";
import "./App.css";
import Navbar from "./components/nav-bar";
import SessionList from "./components/SessionList";
import NewSessionPanel from "./components/NewSessionPanel";
import ChatPanel from "./components/ChatPanel";
import { createSession, listDocuments, streamChat } from "./lib/api";
import { loadState, saveState, newClientId } from "./lib/storage";

const clock = () =>
  new Date().toLocaleTimeString("en-US", { hour: "numeric", minute: "numeric" });

export default function App() {
  // Read persisted state from localStorage exactly once, on mount.
  const [initial] = useState(loadState);
  const [sessions, setSessions] = useState(initial.sessions);
  const [activeKey, setActiveKey] = useState(initial.activeKey);
  // "chat" shows the active session; "new" shows the ingestion panel (rail stays visible).
  const [view, setView] = useState(initial.sessions.length ? "chat" : "new");

  const [documents, setDocuments] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [busy, setBusy] = useState(false); // indexing / reopening
  const [busyLabel, setBusyLabel] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");

  // Persist history whenever it changes.
  useEffect(() => {
    saveState({ sessions, activeKey });
  }, [sessions, activeKey]);

  const activeSession = sessions.find((s) => s.clientId === activeKey) || null;

  const loadDocuments = async () => {
    setLoadingDocs(true);
    try {
      setDocuments(await listDocuments());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingDocs(false);
    }
  };

  // Fetch the library the first time we need the new-session panel.
  useEffect(() => {
    if (view === "new" && documents.length === 0 && !loadingDocs) loadDocuments();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  const openNew = () => {
    setError("");
    setView("new");
  };

  const cancelNew = () => {
    if (sessions.length) {
      setError("");
      setView("chat");
    }
  };

  const addSession = (data, source, files) => {
    const session = {
      clientId: newClientId(),
      serverId: data.session_id,
      title: data.title || files.join(", "),
      source,
      files: data.files || files,
      messages: [
        {
          role: "assistant",
          content: `Indexed ${(data.files || files).join(", ")}. Ask me anything about it.`,
          time: clock(),
        },
      ],
      createdAt: Date.now(),
      needsReopen: false,
    };
    setSessions((prev) => [session, ...prev]);
    setActiveKey(session.clientId);
    setView("chat");
  };

  const createFromDocument = async (doc) => {
    setBusy(true);
    setBusyLabel(`Indexing ${doc.name}…`);
    setError("");
    try {
      const data = await createSession({ documentId: doc.id });
      addSession(data, { kind: "server", ids: [doc.id] }, [doc.name]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  };

  const createFromUpload = async (files) => {
    setBusy(true);
    setBusyLabel(`Indexing ${files.map((f) => f.name).join(", ")}…`);
    setError("");
    try {
      const data = await createSession({ files });
      addSession(data, { kind: "upload", names: files.map((f) => f.name) },
        files.map((f) => f.name));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  };

  const selectSession = (clientId) => {
    setError("");
    setActiveKey(clientId);
    setView("chat");
  };

  const deleteSession = (clientId) => {
    const next = sessions.filter((s) => s.clientId !== clientId);
    setSessions(next);
    if (clientId === activeKey) {
      if (next.length) setActiveKey(next[0].clientId);
      else {
        setActiveKey(null);
        setView("new");
      }
    }
  };

  const patchLast = (clientId, updater) =>
    setSessions((prev) =>
      prev.map((s) => {
        if (s.clientId !== clientId) return s;
        const msgs = s.messages.slice();
        msgs[msgs.length - 1] = updater(msgs[msgs.length - 1]);
        return { ...s, messages: msgs };
      })
    );

  const sendMessage = async (text) => {
    if (!activeSession || streaming) return;
    const targetKey = activeSession.clientId;
    const serverId = activeSession.serverId;

    setError("");
    setSessions((prev) =>
      prev.map((s) =>
        s.clientId === targetKey
          ? {
              ...s,
              messages: [
                ...s.messages,
                { role: "user", content: text, time: clock() },
                { role: "assistant", content: "", time: clock(), streaming: true },
              ],
            }
          : s
      )
    );
    setStreaming(true);

    try {
      const { sources } = await streamChat({
        sessionId: serverId,
        question: text,
        onToken: (tok) => patchLast(targetKey, (m) => ({ ...m, content: m.content + tok })),
      });
      patchLast(targetKey, (m) => ({ ...m, streaming: false, sources }));
    } catch (err) {
      if (err.code === 404) {
        setSessions((prev) =>
          prev.map((s) => (s.clientId === targetKey ? { ...s, needsReopen: true } : s))
        );
        patchLast(targetKey, (m) => ({
          ...m,
          streaming: false,
          content: m.content || "⚠️ This session is no longer on the server — reopen it to continue.",
        }));
      } else {
        patchLast(targetKey, (m) => ({
          ...m,
          streaming: false,
          content: (m.content ? m.content + "\n\n" : "") + `⚠️ ${err.message}`,
        }));
        setError(err.message);
      }
    } finally {
      setStreaming(false);
    }
  };

  const reopenSession = async (clientId) => {
    const s = sessions.find((x) => x.clientId === clientId);
    if (!s || s.source?.kind !== "server") return;
    setBusy(true);
    setBusyLabel("Reopening…");
    setError("");
    try {
      const data = await createSession({ documentIds: s.source.ids });
      setSessions((prev) =>
        prev.map((x) =>
          x.clientId === clientId ? { ...x, serverId: data.session_id, needsReopen: false } : x
        )
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  };

  return (
    <div className="app">
      <Navbar />
      <div className="layout">
        <SessionList
          sessions={sessions}
          activeKey={activeKey}
          creating={view === "new"}
          onSelect={selectSession}
          onDelete={deleteSession}
          onNew={openNew}
        />

        {view === "new" ? (
          <NewSessionPanel
            documents={documents}
            loadingDocs={loadingDocs}
            onPickDocument={createFromDocument}
            onUpload={createFromUpload}
            busy={busy}
            busyLabel={busyLabel}
            error={error}
            canCancel={sessions.length > 0}
            onCancel={cancelNew}
          />
        ) : (
          <ChatPanel
            session={activeSession}
            streaming={streaming}
            error={error}
            onSend={sendMessage}
            onReopen={reopenSession}
          />
        )}
      </div>
    </div>
  );
}
