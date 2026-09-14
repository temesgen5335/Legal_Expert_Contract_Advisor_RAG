function relTime(ts) {
  if (!ts) return "";
  const secs = Math.floor((Date.now() - ts) / 1000);
  if (secs < 60) return "just now";
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return new Date(ts).toLocaleDateString();
}

export default function SessionList({ sessions, activeKey, onSelect, onDelete, onNew, creating }) {
  return (
    <aside className="rail">
      <button className="new-chat-btn" onClick={onNew}>
        + New chat
      </button>

      <div className="rail-list">
        {sessions.length === 0 && !creating && (
          <p className="rail-empty">No chats yet.</p>
        )}
        {sessions.map((s) => (
          <div
            key={s.clientId}
            className={`rail-item ${s.clientId === activeKey && !creating ? "active" : ""}`}
            onClick={() => onSelect(s.clientId)}
          >
            <div className="rail-item-main">
              <span className="rail-item-title">{s.title}</span>
              <span className="rail-item-meta">
                {relTime(s.createdAt)}
                {s.needsReopen && " · offline"}
              </span>
            </div>
            <button
              className="rail-item-del"
              title="Delete chat"
              onClick={(e) => {
                e.stopPropagation();
                onDelete(s.clientId);
              }}
            >
              ×
            </button>
          </div>
        ))}
      </div>
    </aside>
  );
}
