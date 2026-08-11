/** Reading code, and reading what changed. */

import { useEffect, useMemo, useRef, useState } from "react";
import { Empty } from "./Shell";

export type FileView = {
  path: string;
  name: string;
  content: string;
  language: string;
  lines: number;
  binary: boolean;
};

export function CodeView({ file, highlight }: { file: FileView | null; highlight?: number }) {
  const lines = useMemo(() => (file ? file.content.split("\n") : []), [file]);
  const marked = useRef<HTMLTableRowElement>(null);

  useEffect(() => {
    marked.current?.scrollIntoView({ block: "center" });
  }, [highlight, file?.path]);

  if (!file) return <Empty>Choose a file in the explorer, or ask the agent to open one.</Empty>;
  if (file.binary) return <Empty>{file.name} is a binary file.</Empty>;

  return (
    <div className="codeview">
      <table className="code-table">
        <tbody>
          {lines.map((line, index) => (
            <tr
              key={index}
              ref={index + 1 === highlight ? marked : undefined}
              className={index + 1 === highlight ? "line-marked" : undefined}
            >
              <td className="gutter">{index + 1}</td>
              <td className="line">{line || " "}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export type DiffFile = {
  path: string;
  name: string;
  created: boolean;
  diff: string;
  added: number;
  removed: number;
  binary?: boolean;
};

type Row = {
  kind: "add" | "del" | "ctx" | "hunk";
  text: string;
  left: number | null;
  right: number | null;
};

/**
 * Parse a unified diff into rows, carrying the line numbers on both sides.
 *
 * Deliberately dumb: the diff is produced by difflib or by git, so this only
 * classifies lines and counts. Re-deriving the diff in the UI would give two
 * answers to the same question — and the line numbers are what make a diff
 * navigable, so they are tracked from the hunk headers rather than guessed.
 */
function parse(diff: string): Row[] {
  let left = 0;
  let right = 0;
  const rows: Row[] = [];

  for (const line of diff.split("\n")) {
    if (line.startsWith("--- ") || line.startsWith("+++ ")) continue;
    if (line.startsWith("@@")) {
      const header = /@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
      if (header) {
        left = parseInt(header[1], 10);
        right = parseInt(header[2], 10);
      }
      rows.push({ kind: "hunk", text: line, left: null, right: null });
      continue;
    }
    if (line.startsWith("+")) {
      rows.push({ kind: "add", text: line.slice(1), left: null, right: right++ });
    } else if (line.startsWith("-")) {
      rows.push({ kind: "del", text: line.slice(1), left: left++, right: null });
    } else {
      rows.push({ kind: "ctx", text: line.replace(/^ /, ""), left: left++, right: right++ });
    }
  }
  return rows;
}

/** Pair deletions with the insertions that replaced them, for side-by-side. */
function pair(rows: Row[]): { left: Row | null; right: Row | null }[] {
  const paired: { left: Row | null; right: Row | null }[] = [];
  let index = 0;

  while (index < rows.length) {
    const row = rows[index];
    if (row.kind === "ctx" || row.kind === "hunk") {
      paired.push({ left: row, right: row });
      index += 1;
      continue;
    }
    const deletions: Row[] = [];
    const insertions: Row[] = [];
    while (index < rows.length && rows[index].kind === "del") deletions.push(rows[index++]);
    while (index < rows.length && rows[index].kind === "add") insertions.push(rows[index++]);
    const height = Math.max(deletions.length, insertions.length);
    for (let offset = 0; offset < height; offset += 1) {
      paired.push({ left: deletions[offset] ?? null, right: insertions[offset] ?? null });
    }
  }
  return paired;
}

export function DiffView({
  files,
  title,
  onOpen,
}: {
  files: DiffFile[];
  title?: string;
  onOpen?: (path: string) => void;
}) {
  const [split, setSplit] = useState(false);
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});

  if (!files.length)
    return <Empty>No changes yet. Edits the agent makes appear here as diffs.</Empty>;

  const added = files.reduce((total, file) => total + file.added, 0);
  const removed = files.reduce((total, file) => total + file.removed, 0);

  return (
    <div className="diffview">
      <div className="diff-toolbar">
        <span className="diff-summary">
          {title ? `${title} · ` : ""}
          {files.length} file{files.length === 1 ? "" : "s"}
          <span className="added"> +{added}</span>
          <span className="removed"> −{removed}</span>
        </span>
        <div className="tabs">
          <button className={split ? "tab" : "tab active"} onClick={() => setSplit(false)}>
            Unified
          </button>
          <button className={split ? "tab active" : "tab"} onClick={() => setSplit(true)}>
            Split
          </button>
        </div>
      </div>

      {files.map((file) => {
        const rows = parse(file.diff);
        const shut = collapsed[file.path];
        return (
          <div key={file.path} className="diff-file">
            <div
              className="diff-head"
              onClick={() => setCollapsed({ ...collapsed, [file.path]: !shut })}
            >
              <span className="tree-glyph">{shut ? "▸" : "▾"}</span>
              <span className="diff-name">{file.name}</span>
              <span className="diff-path" title={file.path}>
                {file.path}
              </span>
              <span className="diff-stats">
                <span className="added">+{file.added}</span>
                <span className="removed">−{file.removed}</span>
                {file.created && <span className="created">new</span>}
              </span>
              {onOpen && (
                <button
                  className="button subtle"
                  onClick={(event) => {
                    event.stopPropagation();
                    onOpen(file.path);
                  }}
                >
                  Open
                </button>
              )}
            </div>

            {!shut && file.binary && <div className="diff-binary">Binary file — not shown.</div>}
            {!shut && !file.binary && (split ? <Split rows={rows} /> : <Unified rows={rows} />)}
          </div>
        );
      })}
    </div>
  );
}

function Unified({ rows }: { rows: Row[] }) {
  return (
    <table className="code-table">
      <tbody>
        {rows.map((row, index) => (
          <tr key={index} className={`diff-${row.kind}`}>
            <td className="gutter num">{row.left ?? ""}</td>
            <td className="gutter num">{row.right ?? ""}</td>
            <td className="gutter">
              {row.kind === "add" ? "+" : row.kind === "del" ? "−" : ""}
            </td>
            <td className="line">{row.text || " "}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Split({ rows }: { rows: Row[] }) {
  const paired = useMemo(() => pair(rows), [rows]);
  return (
    <table className="code-table split">
      <tbody>
        {paired.map((entry, index) =>
          entry.left?.kind === "hunk" ? (
            <tr key={index} className="diff-hunk">
              <td className="gutter num" />
              <td className="line" colSpan={3}>
                {entry.left.text}
              </td>
            </tr>
          ) : (
            <tr key={index}>
              <td className="gutter num">{entry.left?.left ?? ""}</td>
              <td className={`line ${entry.left ? `diff-${entry.left.kind}` : "diff-blank"}`}>
                {entry.left?.text || " "}
              </td>
              <td className="gutter num">{entry.right?.right ?? ""}</td>
              <td className={`line ${entry.right ? `diff-${entry.right.kind}` : "diff-blank"}`}>
                {entry.right?.text || " "}
              </td>
            </tr>
          )
        )}
      </tbody>
    </table>
  );
}
