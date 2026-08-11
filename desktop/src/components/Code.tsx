/** Reading code, and reading what changed. */

import { useMemo } from "react";
import { Empty } from "./Shell";

export type FileView = {
  path: string;
  name: string;
  content: string;
  language: string;
  lines: number;
  binary: boolean;
};

export function CodeView({ file }: { file: FileView | null }) {
  const lines = useMemo(() => (file ? file.content.split("\n") : []), [file]);

  if (!file) return <Empty>Choose a file in the explorer, or ask the agent to open one.</Empty>;
  if (file.binary) return <Empty>{file.name} is a binary file.</Empty>;

  return (
    <div className="codeview">
      <table className="code-table">
        <tbody>
          {lines.map((line, index) => (
            <tr key={index}>
              <td className="gutter">{index + 1}</td>
              <td className="line">{line || " "}</td>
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
};

type Row = { kind: "add" | "del" | "ctx" | "hunk"; text: string };

/**
 * Parse a unified diff into rows.
 *
 * Deliberately dumb: the server produces the diff with difflib, so this only
 * has to classify lines. Re-deriving the diff in the UI would give two answers
 * to the same question.
 */
function parse(diff: string): Row[] {
  return diff
    .split("\n")
    .filter((line) => !line.startsWith("--- ") && !line.startsWith("+++ "))
    .map((line) => {
      if (line.startsWith("@@")) return { kind: "hunk" as const, text: line };
      if (line.startsWith("+")) return { kind: "add" as const, text: line.slice(1) };
      if (line.startsWith("-")) return { kind: "del" as const, text: line.slice(1) };
      return { kind: "ctx" as const, text: line.replace(/^ /, "") };
    });
}

export function DiffView({ files }: { files: DiffFile[] }) {
  if (!files.length) return <Empty>No changes yet. Edits the agent makes appear here as diffs.</Empty>;

  return (
    <div className="diffview">
      {files.map((file) => (
        <div key={file.path} className="diff-file">
          <div className="diff-head">
            <span className="diff-name">{file.name}</span>
            <span className="diff-path">{file.path}</span>
            <span className="diff-stats">
              <span className="added">+{file.added}</span>
              <span className="removed">−{file.removed}</span>
              {file.created && <span className="created">new</span>}
            </span>
          </div>
          <table className="code-table">
            <tbody>
              {parse(file.diff).map((row, index) => (
                <tr key={index} className={`diff-${row.kind}`}>
                  <td className="gutter">
                    {row.kind === "add" ? "+" : row.kind === "del" ? "−" : ""}
                  </td>
                  <td className="line">{row.text || " "}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}
