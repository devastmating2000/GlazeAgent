/** The conversation: transcript and composer. */

import { useEffect, useRef, useState } from "react";
import type { Message } from "../state/useAgent";

function Meta({ message }: { message: Message }) {
  if (message.role !== "assistant" || message.streaming) return null;
  const bits: string[] = [];
  if (message.duration) bits.push(`${message.duration.toFixed(1)}s`);
  if (message.tools?.length) bits.push(`${message.tools.length} tools`);
  // Confidence is only worth showing when it is low enough to matter — a
  // "98% confident" badge on every reply is noise that trains people to ignore
  // the one time it says 40%.
  if (typeof message.confidence === "number" && message.confidence < 0.7) {
    bits.push(`${Math.round(message.confidence * 100)}% confident`);
  }
  if (!bits.length) return null;
  return <div className="msg-meta">{bits.join(" · ")}</div>;
}

export function Transcript({ messages, busy }: { messages: Message[]; busy: boolean }) {
  const endRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);

  // Follow the stream, but stop following the moment the user scrolls up to
  // read something — yanking them back to the bottom is the single most
  // irritating thing a streaming view can do.
  useEffect(() => {
    if (stickRef.current) endRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  return (
    <div
      className="transcript"
      onScroll={(event) => {
        const el = event.currentTarget;
        stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
      }}
    >
      {messages.length === 0 && (
        <div className="welcome">
          <p className="welcome-title">Ask for something.</p>
          <p className="welcome-body">
            The agent works in the open project. Everything it runs shows up in
            Activity, and anything that changes a file can be reviewed as a diff
            before you keep it.
          </p>
        </div>
      )}

      {messages.map((message) => (
        <article key={message.id} className={`msg ${message.role}`}>
          <div className="msg-role">{message.role === "user" ? "You" : "Agent"}</div>
          <div className="msg-body">
            {message.text || (message.streaming ? <Working /> : null)}
            {message.streaming && message.text && <span className="caret" />}
          </div>
          <Meta message={message} />
        </article>
      ))}

      {busy && !messages.some((m) => m.streaming) && (
        <article className="msg assistant">
          <div className="msg-role">Agent</div>
          <div className="msg-body">
            <Working />
          </div>
        </article>
      )}
      <div ref={endRef} />
    </div>
  );
}

function Working() {
  return (
    <span className="working">
      <span /> <span /> <span />
    </span>
  );
}

export function Composer({
  busy,
  onSend,
  onCancel,
}: {
  busy: boolean;
  onSend: (text: string) => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState("");
  const areaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const area = areaRef.current;
    if (!area) return;
    // Grow with the content up to a ceiling: a fixed one-line box makes people
    // write one-line prompts.
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, 220)}px`;
  }, [text]);

  const submit = () => {
    if (!text.trim() || busy) return;
    onSend(text);
    setText("");
  };

  return (
    <div className="composer">
      <textarea
        ref={areaRef}
        value={text}
        rows={1}
        placeholder={busy ? "Working… Esc to stop" : "Ask, or describe a change to make"}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            submit();
          }
          if (event.key === "Escape" && busy) onCancel();
        }}
      />
      <div className="composer-actions">
        <span className="hint">↵ send · ⇧↵ newline</span>
        {busy ? (
          <button className="stop" onClick={onCancel}>
            Stop
          </button>
        ) : (
          <button className="send" onClick={submit} disabled={!text.trim()}>
            Send
          </button>
        )}
      </div>
    </div>
  );
}
