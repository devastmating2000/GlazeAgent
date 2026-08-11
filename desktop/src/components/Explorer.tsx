/** The left rail: sessions, working-tree changes, and the project tree. */

import { useState } from "react";
import type { GitStatus } from "../api/client";
import type { Session } from "../state/useAgent";

export type TreeNode = {
  name: string;
  path: string;
  kind: "file" | "directory";
  children?: TreeNode[];
  loaded?: boolean;
  language?: string;
  size?: number;
};

export function Sessions({
  sessions,
  current,
  onSelect,
  onNew,
}: {
  sessions: Session[];
  current: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
}) {
  const [open, setOpen] = useState(true);
  return (
    <div className="rail-section">
      <div className="rail-head" onClick={() => setOpen(!open)}>
        <span className="tree-glyph">{open ? "▾" : "▸"}</span>
        <span>Sessions</span>
        <button
          className="icon-button"
          onClick={(event) => {
            event.stopPropagation();
            onNew();
          }}
          title="New session"
        >
          ＋
        </button>
      </div>
      {open && (
        <ul className="session-list">
          {sessions.length === 0 && <li className="rail-empty">No sessions yet.</li>}
          {sessions.map((session) => (
            <li
              key={session.id}
              className={session.id === current ? "session current" : "session"}
              onClick={() => onSelect(session.id)}
            >
              <span className="session-title">{session.title}</span>
              <span className="session-meta">{session.turns} turns</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/**
 * The working tree, as version control sees it.
 *
 * This is the panel that turns "the agent edited some files" into something
 * reviewable: every path that differs from HEAD, whatever produced it — the
 * agent, an editor, or a `git checkout` in another terminal. Change sets show
 * what one edit did; this shows what the project currently *is*.
 */
export function Changes({
  git,
  selected,
  onSelect,
  onRefresh,
}: {
  git: GitStatus | null;
  selected: string | null;
  onSelect: (path: string) => void;
  onRefresh: () => void;
}) {
  const [open, setOpen] = useState(true);
  if (!git?.repository) return null;

  return (
    <div className="rail-section">
      <div className="rail-head" onClick={() => setOpen(!open)}>
        <span className="tree-glyph">{open ? "▾" : "▸"}</span>
        <span>Changes</span>
        {git.files.length > 0 && <span className="rail-count">{git.files.length}</span>}
        <button
          className="icon-button"
          onClick={(event) => {
            event.stopPropagation();
            onRefresh();
          }}
          title="Refresh"
        >
          ⟳
        </button>
      </div>
      {open && (
        <ul className="change-list">
          {git.files.length === 0 && <li className="rail-empty">Working tree is clean.</li>}
          {git.files.map((file) => (
            <li
              key={file.path}
              className={`change-row ${selected === file.path ? "selected" : ""}`}
              onClick={() => onSelect(file.path)}
              title={file.path}
            >
              <span className={`change-mark ${file.status}`}>{file.status[0].toUpperCase()}</span>
              <span className="change-name">{file.name}</span>
              <span className="change-dir">{dirname(file.path)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function dirname(path: string): string {
  const index = path.lastIndexOf("/");
  return index <= 0 ? "" : path.slice(0, index);
}

function Node({
  node,
  depth,
  selected,
  onOpen,
  onExpand,
}: {
  node: TreeNode;
  depth: number;
  selected: string | null;
  onOpen: (node: TreeNode) => void;
  onExpand: (node: TreeNode) => Promise<TreeNode[]>;
}) {
  const [open, setOpen] = useState(depth === 0);
  const [children, setChildren] = useState<TreeNode[] | null>(node.children ?? null);
  const [loading, setLoading] = useState(false);

  const toggle = async () => {
    const next = !open;
    setOpen(next);
    // Children are fetched on first expand rather than up front: walking a
    // whole repository to draw a tree nobody has opened is seconds of nothing.
    if (next && (children === null || children.length === 0) && !node.loaded) {
      setLoading(true);
      try {
        setChildren(await onExpand(node));
      } finally {
        setLoading(false);
      }
    }
  };

  if (node.kind === "file") {
    return (
      <li
        className={`tree-row file ${selected === node.path ? "selected" : ""}`}
        style={{ paddingLeft: 10 + depth * 12 }}
        onClick={() => onOpen(node)}
      >
        <span className="tree-glyph">·</span>
        <span className="tree-name">{node.name}</span>
      </li>
    );
  }

  return (
    <>
      <li
        className="tree-row directory"
        style={{ paddingLeft: 10 + depth * 12 }}
        onClick={toggle}
      >
        <span className="tree-glyph">{open ? "▾" : "▸"}</span>
        <span className="tree-name">{node.name}</span>
        {loading && <span className="tree-loading">…</span>}
      </li>
      {open &&
        (children ?? []).map((child) => (
          <Node
            key={child.path}
            node={child}
            depth={depth + 1}
            selected={selected}
            onOpen={onOpen}
            onExpand={onExpand}
          />
        ))}
    </>
  );
}

export function FileTree({
  entries,
  selected,
  onOpen,
  onExpand,
  onRefresh,
}: {
  entries: TreeNode[];
  selected: string | null;
  onOpen: (node: TreeNode) => void;
  onExpand: (node: TreeNode) => Promise<TreeNode[]>;
  onRefresh?: () => void;
}) {
  return (
    <div className="rail-section grow">
      <div className="rail-head">
        <span className="tree-glyph">▾</span>
        <span>Project</span>
        {onRefresh && (
          <button className="icon-button" onClick={onRefresh} title="Refresh">
            ⟳
          </button>
        )}
      </div>
      {entries.length === 0 ? (
        <div className="rail-empty">Open a project to browse it.</div>
      ) : (
        <ul className="tree">
          {entries.map((node) => (
            <Node
              key={node.path}
              node={node}
              depth={0}
              selected={selected}
              onOpen={onOpen}
              onExpand={onExpand}
            />
          ))}
        </ul>
      )}
    </div>
  );
}
