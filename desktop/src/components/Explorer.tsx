/** The left rail: sessions, and the project tree. */

import { useState } from "react";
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
  return (
    <div className="rail-section">
      <div className="rail-head">
        <span>Sessions</span>
        <button className="icon-button" onClick={onNew} title="New session">
          ＋
        </button>
      </div>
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
    </div>
  );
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
}: {
  entries: TreeNode[];
  selected: string | null;
  onOpen: (node: TreeNode) => void;
  onExpand: (node: TreeNode) => Promise<TreeNode[]>;
}) {
  return (
    <div className="rail-section grow">
      <div className="rail-head">
        <span>Project</span>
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
