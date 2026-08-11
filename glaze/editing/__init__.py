"""Editing: changing code the way a careful person would.

Two ideas, and everything else follows from them.

**Edits are located by content, not by position.** :mod:`.patch` resolves an
anchor — a snippet the model read — to exactly one place, and refuses when the
answer is ambiguous. Line numbers are stale the moment anything else touches
the file, and an edit that lands confidently in the wrong place produces no
error and wrong code.

**Edits land together or not at all.** :mod:`.changeset` validates every edit
before writing any of them, snapshots each touched file under one rollback
checkpoint, and reverses the whole set automatically if the result stopped
parsing. Half a refactor is worse than none.
"""

from __future__ import annotations

from glaze.editing.changeset import (
    Applied,
    ChangeSet,
    ChangeSetError,
    FileChange,
    Preview,
)
from glaze.editing.patch import (
    AnchorError,
    Edit,
    EditError,
    EditKind,
    Match,
    apply_edit,
    diff_stats,
    resolve,
    unified_diff,
)

__all__ = [
    "AnchorError",
    "Applied",
    "ChangeSet",
    "ChangeSetError",
    "Edit",
    "EditError",
    "EditKind",
    "FileChange",
    "Match",
    "Preview",
    "apply_edit",
    "diff_stats",
    "resolve",
    "unified_diff",
]
