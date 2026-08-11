/** What the agent is doing, and the detail behind one entry. */

import type { Activity } from "../state/useAgent";
import { Empty } from "./Shell";

const GLYPH: Record<Activity["kind"], string> = {
  tool: "⚙",
  plan: "◇",
  reflection: "↻",
  job: "⧗",
  verdict: "✓",
  note: "!",
};

export function ActivityList({
  entries,
  selected,
  onSelect,
}: {
  entries: Activity[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  if (!entries.length) {
    return <Empty>Tool calls, plans and background work appear here as they happen.</Empty>;
  }
  return (
    <ul className="activity">
      {entries
        .slice()
        .reverse()
        .map((entry) => (
          <li
            key={entry.id}
            className={`activity-row ${entry.state} ${selected === entry.id ? "selected" : ""}`}
            onClick={() => onSelect(entry.id)}
          >
            <span className={`activity-glyph ${entry.state}`}>{GLYPH[entry.kind]}</span>
            <div className="activity-main">
              <div className="activity-title">
                <span className="activity-name">{entry.title}</span>
                {entry.duration ? (
                  <span className="activity-time">{entry.duration.toFixed(2)}s</span>
                ) : entry.state === "running" ? (
                  <span className="activity-time running">running</span>
                ) : null}
              </div>
              {entry.detail && <div className="activity-detail">{entry.detail}</div>}
            </div>
          </li>
        ))}
    </ul>
  );
}

export function ActivityDetail({ entry }: { entry: Activity | null }) {
  if (!entry) return <Empty>Select something in Activity to see what it did.</Empty>;
  return (
    <div className="detail">
      <div className="detail-head">
        <span className={`badge ${entry.state}`}>{entry.state}</span>
        <span className="detail-title">{entry.title}</span>
      </div>

      {entry.detail && <p className="detail-summary">{entry.detail}</p>}

      {entry.arguments && Object.keys(entry.arguments).length > 0 && (
        <>
          <h3>Arguments</h3>
          <pre className="code">{JSON.stringify(entry.arguments, null, 2)}</pre>
        </>
      )}

      {entry.output && (
        <>
          <h3>Output</h3>
          <pre className="code">{entry.output}</pre>
        </>
      )}
    </div>
  );
}
