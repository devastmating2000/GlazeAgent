/**
 * The command palette: one keystroke to anything.
 *
 * ⌘K opens it. Typing filters commands; typing after `>` searches file contents
 * instead of names; everything else searches the project by filename. The
 * search runs on the agent side because it is the process that knows where the
 * project is and what is worth ignoring.
 *
 * Results are debounced rather than fetched per keystroke — a project-wide walk
 * on every character is how a search box starts feeling like a network.
 */

import { useEffect, useMemo, useRef, useState } from "react";

type Api = {
  get: <T>(route: string, params?: Record<string, string>) => Promise<T>;
};

export type Command = {
  id: string;
  title: string;
  hint?: string;
  group: string;
  run: () => void;
};

type FileHit = { path: string; relative: string; name: string; language: string };
type LineHit = { path: string; relative: string; line: number; text: string };

const DEBOUNCE_MS = 120;

export function Palette({
  api,
  commands,
  onOpenFile,
  onClose,
}: {
  api: Api;
  commands: Command[];
  onOpenFile: (path: string, line?: number) => void;
  onClose: () => void;
}) {
  const [query, setQuery] = useState("");
  const [files, setFiles] = useState<FileHit[]>([]);
  const [lines, setLines] = useState<LineHit[]>([]);
  const [cursor, setCursor] = useState(0);
  const [searching, setSearching] = useState(false);
  const listRef = useRef<HTMLUListElement>(null);

  const contentMode = query.startsWith(">");
  const needle = contentMode ? query.slice(1).trim() : query.trim();

  useEffect(() => {
    if (needle.length < 2) {
      setFiles([]);
      setLines([]);
      return;
    }
    let cancelled = false;
    setSearching(true);
    const timer = window.setTimeout(async () => {
      try {
        const payload = await api.get<{ files: FileHit[]; matches: LineHit[] }>("/api/search", {
          q: needle,
          kind: contentMode ? "content" : "files",
        });
        if (cancelled) return;
        setFiles(payload.files.slice(0, 40));
        setLines(payload.matches.slice(0, 40));
      } catch {
        if (!cancelled) {
          setFiles([]);
          setLines([]);
        }
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, DEBOUNCE_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [api, needle, contentMode]);

  const matchedCommands = useMemo(() => {
    if (contentMode) return [];
    const lower = needle.toLowerCase();
    return commands.filter(
      (command) =>
        !lower ||
        command.title.toLowerCase().includes(lower) ||
        command.group.toLowerCase().includes(lower)
    );
  }, [commands, needle, contentMode]);

  type Row =
    | { kind: "command"; command: Command }
    | { kind: "file"; hit: FileHit }
    | { kind: "line"; hit: LineHit };

  const rows: Row[] = useMemo(
    () => [
      ...matchedCommands.map((command) => ({ kind: "command" as const, command })),
      ...files.map((hit) => ({ kind: "file" as const, hit })),
      ...lines.map((hit) => ({ kind: "line" as const, hit })),
    ],
    [matchedCommands, files, lines]
  );

  useEffect(() => setCursor(0), [query]);

  useEffect(() => {
    const element = listRef.current?.children[cursor] as HTMLElement | undefined;
    element?.scrollIntoView({ block: "nearest" });
  }, [cursor]);

  const choose = (row: Row) => {
    onClose();
    if (row.kind === "command") row.command.run();
    else if (row.kind === "file") onOpenFile(row.hit.path);
    else onOpenFile(row.hit.path, row.hit.line);
  };

  const onKey = (event: React.KeyboardEvent) => {
    if (event.key === "Escape") return onClose();
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setCursor((index) => Math.min(index + 1, rows.length - 1));
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      setCursor((index) => Math.max(index - 1, 0));
    }
    if (event.key === "Enter" && rows[cursor]) {
      event.preventDefault();
      choose(rows[cursor]);
    }
  };

  return (
    <div className="modal-scrim palette-scrim" onClick={onClose}>
      <div className="palette" onClick={(event) => event.stopPropagation()}>
        <input
          className="palette-input"
          autoFocus
          value={query}
          placeholder="Type a command, a filename, or > to search inside files"
          spellCheck={false}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={onKey}
        />

        <ul className="palette-list" ref={listRef}>
          {rows.length === 0 && (
            <li className="palette-empty">
              {searching ? "Searching…" : needle.length >= 2 ? "Nothing found." : "Start typing."}
            </li>
          )}
          {rows.map((row, index) => (
            <li
              key={
                row.kind === "command"
                  ? row.command.id
                  : row.kind === "file"
                    ? `f:${row.hit.path}`
                    : `l:${row.hit.path}:${row.hit.line}`
              }
              className={index === cursor ? "palette-row selected" : "palette-row"}
              onMouseEnter={() => setCursor(index)}
              onClick={() => choose(row)}
            >
              {row.kind === "command" && (
                <>
                  <span className="palette-group">{row.command.group}</span>
                  <span className="palette-title">{row.command.title}</span>
                  {row.command.hint && <span className="palette-hint">{row.command.hint}</span>}
                </>
              )}
              {row.kind === "file" && (
                <>
                  <span className="palette-group">file</span>
                  <span className="palette-title mono">{row.hit.name}</span>
                  <span className="palette-hint mono">{row.hit.relative}</span>
                </>
              )}
              {row.kind === "line" && (
                <>
                  <span className="palette-group mono">{row.hit.line}</span>
                  <span className="palette-title mono">{row.hit.text}</span>
                  <span className="palette-hint mono">{row.hit.relative}</span>
                </>
              )}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
