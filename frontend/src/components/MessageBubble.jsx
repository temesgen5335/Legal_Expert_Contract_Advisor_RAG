import Sources from "./Sources";

export default function MessageBubble({ message }) {
  const isUser = message.role === "user";
  const thinking = message.streaming && !message.content;

  return (
    <div className={`message-row ${isUser ? "from-user" : "from-bot"}`}>
      <div className={`bubble ${isUser ? "bubble-user" : "bubble-bot"}`}>
        <div className="bubble-role">{isUser ? "You" : "Contract Advisor"}</div>

        {thinking ? (
          <p className="bubble-text thinking">
            thinking<span className="dots">…</span>
          </p>
        ) : (
          <p className="bubble-text">
            {message.content}
            {message.streaming && <span className="caret">▋</span>}
          </p>
        )}

        {!isUser && !message.streaming && <Sources sources={message.sources} />}
        {message.time && <small className="bubble-time">{message.time}</small>}
      </div>
    </div>
  );
}
