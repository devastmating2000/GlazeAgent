"""Git, as the desktop needs to see it: a branch, a change list, and diffs.

The agent already has a full ``git`` skill. This is not that. This is the
read-only projection the *interface* needs — what changed in the working tree,
right now, so the review panel can show it beside the conversation that caused
it. It runs no command that writes, which is what lets the UI call it on every
tool completion without asking anyone's permission first.

Two things it deliberately does not do. It does not parse porcelain v2 or
rename detection: the panel needs a path and a status letter, and the extra
grammar buys nothing it would render. And it does not fall over on a folder that
is not a repository — most folders are not, and an empty change list is the
correct answer rather than an error to display.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from glaze.core.types import JSONObject
from glaze.observability.logging import get_logger

_log = get_logger("server.vcs")

#: A diff nobody will scroll through is a diff worth truncating. Large enough
#: for a real refactor, small enough that the renderer stays responsive.
MAX_DIFF_BYTES = 400_000

#: Git can hang on a broken index or a network remote; the UI cannot.
TIMEOUT = 15.0

_STATUS_WORDS = {
    "M": "modified",
    "A": "added",
    "D": "deleted",
    "R": "renamed",
    "C": "copied",
    "U": "conflicted",
    "?": "untracked",
    "!": "ignored",
    " ": "",
}


async def run(root: Path, *args: str, timeout: float = TIMEOUT) -> tuple[int, str, str]:
    """Run one git command in ``root`` without blocking the event loop."""

    def _call() -> tuple[int, str, str]:
        try:
            completed = subprocess.run(  # noqa: S603 - fixed argv, never a shell
                ["git", "--no-optional-locks", *args],
                cwd=str(root),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError:
            return 127, "", "git is not installed"
        except subprocess.SubprocessError as exc:
            return 1, "", str(exc)
        return completed.returncode, completed.stdout, completed.stderr

    return await asyncio.to_thread(_call)


async def is_repository(root: Path) -> bool:
    code, out, _ = await run(root, "rev-parse", "--is-inside-work-tree")
    return code == 0 and out.strip() == "true"


async def status(root: Path) -> JSONObject:
    """Branch, upstream distance, and the files that differ from HEAD.

    Staged and unstaged changes are reported separately because they mean
    different things to a reviewer: one is what you have decided to keep.
    """
    if not await is_repository(root):
        return {"repository": False, "files": [], "branch": "", "clean": True}

    branch = (await run(root, "rev-parse", "--abbrev-ref", "HEAD"))[1].strip()
    code, out, _ = await run(root, "status", "--porcelain=v1", "-z", "--untracked-files=normal")
    files: list[JSONObject] = []
    if code == 0:
        files = _parse_status(out)

    ahead = behind = 0
    counts = (await run(root, "rev-list", "--left-right", "--count", "@{upstream}...HEAD"))[1]
    parts = counts.split()
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        behind, ahead = int(parts[0]), int(parts[1])

    last = (await run(root, "log", "-1", "--pretty=%h %s"))[1].strip()

    return {
        "repository": True,
        "branch": branch,
        "ahead": ahead,
        "behind": behind,
        "last_commit": last,
        "files": files,
        "clean": not files,
        "staged": sum(1 for entry in files if entry["staged"]),
        "untracked": sum(1 for entry in files if entry["status"] == "untracked"),
    }


def _parse_status(raw: str) -> list[JSONObject]:
    """Turn ``git status -z`` output into rows.

    The NUL-separated form is used because filenames with spaces and quotes are
    normal and the human-readable form escapes them into something that has to
    be un-escaped again.
    """
    files: list[JSONObject] = []
    records = [record for record in raw.split("\0") if record]
    index = 0
    while index < len(records):
        record = records[index]
        index += 1
        if len(record) < 3:
            continue
        index_state, work_state, path = record[0], record[1], record[3:]
        original = ""
        if index_state in {"R", "C"} and index < len(records):
            # A rename is two records: the new path, then the old one.
            original = records[index]
            index += 1
        state = index_state if index_state not in {" ", "?"} else work_state
        files.append(
            {
                "path": path,
                "name": Path(path).name,
                "status": _STATUS_WORDS.get(state, state),
                "staged": index_state not in {" ", "?"},
                "unstaged": work_state not in {" ", "?"} or index_state == "?",
                "original": original,
            }
        )
    files.sort(key=lambda entry: str(entry["path"]))
    return files


async def diff(root: Path, path: str = "", *, staged: bool = False) -> JSONObject:
    """The working-tree diff, for one path or the whole tree.

    Untracked files have no diff to show — git has nothing to compare against —
    so they are rendered as an all-added patch instead of appearing as an empty
    panel that looks like a bug.
    """
    if not await is_repository(root):
        return {"repository": False, "files": []}

    args = ["diff", "--no-color", "--no-ext-diff", "--unified=3"]
    if staged:
        args.append("--cached")
    if path:
        args += ["--", path]
    code, out, err = await run(root, *args)
    if code not in {0, 1}:
        _log.debug("git diff failed", extra={"error": err.strip()})
        return {"repository": True, "files": [], "error": err.strip()[:300]}

    files = _split_patch(out)
    if not staged:
        files.extend(await _untracked_patches(root, path))
    total = sum(len(entry["diff"]) for entry in files)
    return {
        "repository": True,
        "files": files,
        "truncated": total > MAX_DIFF_BYTES,
        "added": sum(int(entry["added"]) for entry in files),
        "removed": sum(int(entry["removed"]) for entry in files),
    }


async def _untracked_patches(root: Path, path: str) -> list[JSONObject]:
    args = ["ls-files", "--others", "--exclude-standard", "-z"]
    if path:
        args += ["--", path]
    code, out, _ = await run(root, *args)
    if code != 0:
        return []

    patches: list[JSONObject] = []
    for relative in (entry for entry in out.split("\0") if entry):
        target = root / relative
        try:
            if target.stat().st_size > MAX_DIFF_BYTES:
                continue
            body = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue  # binary or unreadable: nothing to render
        lines = body.splitlines()
        patches.append(
            {
                "path": relative,
                "name": Path(relative).name,
                "created": True,
                "binary": False,
                "added": len(lines),
                "removed": 0,
                "diff": f"@@ -0,0 +1,{len(lines)} @@\n" + "\n".join(f"+{line}" for line in lines),
            }
        )
    return patches


def _split_patch(patch: str) -> list[JSONObject]:
    """Split a multi-file unified diff into one entry per file."""
    files: list[JSONObject] = []
    current: dict[str, object] | None = None
    body: list[str] = []
    budget = MAX_DIFF_BYTES

    def flush() -> None:
        nonlocal current, body
        if current is None:
            return
        text = "\n".join(body)
        current["diff"] = text
        current["added"] = sum(1 for line in body if line.startswith("+") and not line.startswith("+++"))
        current["removed"] = sum(1 for line in body if line.startswith("-") and not line.startswith("---"))
        files.append(dict(current))  # type: ignore[arg-type]
        current, body = None, []

    for line in patch.splitlines():
        if line.startswith("diff --git "):
            flush()
            path = _path_from_header(line)
            current = {
                "path": path,
                "name": Path(path).name,
                "created": False,
                "binary": False,
                "diff": "",
                "added": 0,
                "removed": 0,
            }
            continue
        if current is None:
            continue
        if line.startswith("new file mode"):
            current["created"] = True
            continue
        if line.startswith("Binary files "):
            current["binary"] = True
            continue
        if line.startswith(("index ", "--- ", "+++ ", "old mode", "deleted file mode", "similarity index", "rename ")):
            continue
        if budget <= 0:
            continue
        budget -= len(line) + 1
        body.append(line)

    flush()
    return files


def _path_from_header(line: str) -> str:
    """Recover the path from ``diff --git a/x b/x``.

    Splitting on ``" b/"`` rather than on spaces is what keeps filenames with
    spaces in them intact.
    """
    remainder = line[len("diff --git ") :]
    marker = remainder.find(" b/")
    if marker == -1:
        return remainder.strip()
    return remainder[marker + 3 :].strip()


async def log(root: Path, limit: int = 20) -> list[JSONObject]:
    """Recent commits, for the panel that shows where the project has been."""
    if not await is_repository(root):
        return []
    separator = "\x1f"
    code, out, _ = await run(
        root,
        "log",
        f"-{max(1, min(limit, 200))}",
        f"--pretty=%h{separator}%an{separator}%ar{separator}%s",
    )
    if code != 0:
        return []
    entries: list[JSONObject] = []
    for line in out.splitlines():
        parts = line.split(separator)
        if len(parts) == 4:
            entries.append(
                {"hash": parts[0], "author": parts[1], "when": parts[2], "subject": parts[3]}
            )
    return entries


__all__ = [
    "MAX_DIFF_BYTES",
    "TIMEOUT",
    "diff",
    "is_repository",
    "log",
    "run",
    "status",
]
