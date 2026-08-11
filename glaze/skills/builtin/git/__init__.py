"""Git: read history, inspect changes, and (with permission) commit and push.

Reading and writing are split across two permissions on purpose. ``vcs.read``
is granted by default — "what did I change?" is the single most common thing to
ask about a working tree, and it cannot break anything. ``vcs.write`` covers
everything that alters history or touches a remote, and those tools are HIGH
risk, so they are confirmed before they run.

Commands are invoked as fixed argument vectors through
:mod:`glaze.core.process`, never through a shell. That means a branch called
``; rm -rf ~`` is just an unusual branch name.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.process import CommandResult, run
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

READ = frozenset({Permission.VCS_READ})
WRITE = frozenset({Permission.VCS_READ, Permission.VCS_WRITE})


class _GitTool(Tool):
    """Shared plumbing: resolve the repository and run git inside it."""

    permissions = READ
    tags = ("git", "development")

    async def _git(
        self, ctx: ToolContext, repo: str | None, *args: str, timeout: float = 60.0
    ) -> CommandResult:
        root = await self._repo_root(ctx, repo)
        return await run(["git", *args], cwd=root, timeout=timeout)

    async def _repo_root(self, ctx: ToolContext, repo: str | None) -> Path:
        start = ctx.resolve_path(repo) if repo else ctx.workspace
        if not start.exists():
            raise ToolExecutionError(f"{start} does not exist")
        result = await run(
            ["git", "rev-parse", "--show-toplevel"], cwd=start if start.is_dir() else start.parent
        )
        if not result.ok:
            raise ToolExecutionError(
                f"{start} is not inside a git repository. Pass `repo` with a path that is."
            )
        return Path(result.stdout.strip())


class _RepoArgs(ToolArgs):
    repo: str | None = Field(
        default=None, description="Path inside the repository. Defaults to the workspace."
    )


class GitStatusTool(_GitTool):
    name = "status"
    description = (
        "Current branch, staged/unstaged/untracked files and how far ahead or "
        "behind the remote you are. Use this before committing anything."
    )
    risk = RiskLevel.SAFE
    examples = ("what have I changed?", "is my branch up to date?")
    args_model = _RepoArgs

    async def execute(self, args: _RepoArgs, ctx: ToolContext) -> dict[str, Any]:
        result = await self._git(ctx, args.repo, "status", "--porcelain=v1", "--branch")
        result.check()
        branch_line, *file_lines = result.stdout.splitlines() or [""]

        staged, unstaged, untracked = [], [], []
        for line in file_lines:
            if len(line) < 3:
                continue
            index, worktree, path = line[0], line[1], line[3:]
            if index == "?" and worktree == "?":
                untracked.append(path)
                continue
            if index not in (" ", "?"):
                staged.append({"path": path, "change": _describe_status(index)})
            if worktree not in (" ", "?"):
                unstaged.append({"path": path, "change": _describe_status(worktree)})

        branch, ahead, behind = _parse_branch_line(branch_line)
        parts = []
        if staged:
            parts.append(f"{len(staged)} staged")
        if unstaged:
            parts.append(f"{len(unstaged)} modified")
        if untracked:
            parts.append(f"{len(untracked)} untracked")
        if ahead:
            parts.append(f"{ahead} ahead")
        if behind:
            parts.append(f"{behind} behind")

        return {
            "branch": branch,
            "ahead": ahead,
            "behind": behind,
            "staged": staged,
            "unstaged": unstaged,
            "untracked": untracked,
            "clean": not (staged or unstaged or untracked),
            "summary": f"On {branch}: " + (", ".join(parts) if parts else "working tree clean"),
        }


class GitLogTool(_GitTool):
    name = "log"
    description = "Recent commits: hash, author, date and subject."
    risk = RiskLevel.SAFE
    examples = ("what did I work on yesterday?", "show the last 5 commits")

    class Args(_RepoArgs):
        limit: int = Field(default=15, ge=1, le=200)
        author: str | None = Field(default=None, description="Filter by author name or email.")
        since: str | None = Field(default=None, description="e.g. '2 days ago', '2026-01-01'.")
        path: str | None = Field(default=None, description="Only commits touching this path.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["log", f"-{args.limit}", "--date=short", "--pretty=%h%x1f%an%x1f%ad%x1f%s"]
        if args.author:
            command += ["--author", args.author]
        if args.since:
            command += ["--since", args.since]
        if args.path:
            command += ["--", args.path]

        result = (await self._git(ctx, args.repo, *command)).check()
        commits = []
        for line in result.stdout.splitlines():
            fields = line.split("\x1f")
            if len(fields) == 4:
                commits.append(
                    {"hash": fields[0], "author": fields[1], "date": fields[2], "subject": fields[3]}
                )
        return {
            "count": len(commits),
            "commits": commits,
            "summary": "\n".join(f"{c['hash']} {c['date']} {c['subject']}" for c in commits)
            or "No commits match.",
        }


class GitDiffTool(_GitTool):
    name = "diff"
    description = (
        "Show changes as a unified diff. Defaults to unstaged work; pass "
        "staged=true for the index, or a revision to compare against."
    )
    risk = RiskLevel.SAFE
    examples = ("show me what I changed", "diff against main")

    class Args(_RepoArgs):
        staged: bool = Field(default=False, description="Diff the index instead of the worktree.")
        revision: str | None = Field(default=None, description="Compare against this ref.")
        path: str | None = None
        stat_only: bool = Field(default=False, description="Just the per-file change counts.")
        max_lines: int = Field(default=400, ge=10, le=5000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["diff"]
        if args.staged:
            command.append("--cached")
        if args.stat_only:
            command.append("--stat")
        if args.revision:
            command.append(args.revision)
        if args.path:
            command += ["--", args.path]

        result = (await self._git(ctx, args.repo, *command)).check()
        lines = result.stdout.splitlines()
        truncated = len(lines) > args.max_lines
        body = "\n".join(lines[: args.max_lines])
        return {
            "diff": body or "(no changes)",
            "lines": len(lines),
            "truncated": truncated,
            "summary": body[:2000] if body else "No changes.",
        }


class GitBranchesTool(_GitTool):
    name = "branches"
    description = "List branches with their last commit, newest first."
    risk = RiskLevel.SAFE

    class Args(_RepoArgs):
        remote: bool = Field(default=False, description="List remote branches instead.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = [
            "for-each-ref",
            "--sort=-committerdate",
            "--format=%(refname:short)%1f%(committerdate:short)%1f%(contents:subject)",
            "refs/remotes" if args.remote else "refs/heads",
        ]
        result = (await self._git(ctx, args.repo, *command)).check()
        current = (await self._git(ctx, args.repo, "branch", "--show-current")).stdout.strip()

        branches = []
        for line in result.stdout.splitlines():
            fields = line.split("\x1f")
            if len(fields) >= 2:
                branches.append(
                    {
                        "name": fields[0],
                        "last_commit": fields[1],
                        "subject": fields[2] if len(fields) > 2 else "",
                        "current": fields[0] == current,
                    }
                )
        return {
            "current": current,
            "count": len(branches),
            "branches": branches,
            "summary": "\n".join(
                f"{'*' if b['current'] else ' '} {b['name']}  ({b['last_commit']})"
                for b in branches[:40]
            ),
        }


class GitShowTool(_GitTool):
    name = "show"
    description = "Full details of one commit, including its diff."
    risk = RiskLevel.SAFE

    class Args(_RepoArgs):
        revision: str = Field(default="HEAD", description="Commit hash, tag or ref.")
        max_lines: int = Field(default=300, ge=10, le=5000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        result = (await self._git(ctx, args.repo, "show", "--date=iso", args.revision)).check()
        lines = result.stdout.splitlines()
        return {
            "revision": args.revision,
            "content": "\n".join(lines[: args.max_lines]),
            "truncated": len(lines) > args.max_lines,
        }


class GitBlameTool(_GitTool):
    name = "blame"
    description = "Who last changed each line of a file, and when."
    risk = RiskLevel.SAFE
    examples = ("who wrote this function?",)

    class Args(_RepoArgs):
        path: str = Field(description="File to blame.")
        start_line: int = Field(default=1, ge=1)
        end_line: int | None = Field(default=None, ge=1)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["blame", "--date=short", "-w"]
        if args.end_line:
            command += ["-L", f"{args.start_line},{args.end_line}"]
        elif args.start_line > 1:
            command += ["-L", f"{args.start_line},+50"]
        command += ["--", args.path]

        result = (await self._git(ctx, args.repo, *command)).check()
        return {"path": args.path, "blame": result.stdout[:8000]}


class GitFileHistoryTool(_GitTool):
    name = "file_history"
    description = "Every commit that touched a file, newest first."
    risk = RiskLevel.SAFE

    class Args(_RepoArgs):
        path: str
        limit: int = Field(default=20, ge=1, le=200)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        result = (
            await self._git(
                ctx, args.repo, "log", f"-{args.limit}", "--follow", "--date=short",
                "--pretty=%h%x1f%an%x1f%ad%x1f%s", "--", args.path,
            )
        ).check()
        commits = [
            dict(zip(("hash", "author", "date", "subject"), line.split("\x1f"), strict=False))
            for line in result.stdout.splitlines()
            if line.count("\x1f") == 3
        ]
        return {"path": args.path, "count": len(commits), "commits": commits}


class GitRemotesTool(_GitTool):
    name = "remotes"
    description = "Configured remotes and their URLs."
    risk = RiskLevel.SAFE
    args_model = _RepoArgs

    async def execute(self, args: _RepoArgs, ctx: ToolContext) -> dict[str, Any]:
        result = (await self._git(ctx, args.repo, "remote", "-v")).check()
        remotes: dict[str, str] = {}
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                remotes[parts[0]] = parts[1]
        return {"remotes": remotes, "summary": "\n".join(f"{k}: {v}" for k, v in remotes.items())}


class GitSearchTool(_GitTool):
    name = "search"
    description = (
        "Search the repository's tracked files for text. Faster and cleaner than "
        "filesystem.search inside a repo because it skips ignored files."
    )
    risk = RiskLevel.SAFE

    class Args(_RepoArgs):
        query: str
        regex: bool = False
        limit: int = Field(default=50, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["grep", "-n", "-I", "--color=never"]
        if not args.regex:
            command.append("--fixed-strings")
        command += ["-e", args.query]

        result = await self._git(ctx, args.repo, *command)
        # git grep exits 1 when there are no matches; that is not an error.
        if not result.ok and result.exit_code != 1:
            result.check()
        matches = result.stdout.splitlines()[: args.limit]
        return {
            "query": args.query,
            "count": len(matches),
            "matches": matches,
            "summary": "\n".join(matches[:30]) or "No matches.",
        }


class GitStashListTool(_GitTool):
    name = "stash_list"
    description = "List stashed changes."
    risk = RiskLevel.SAFE
    args_model = _RepoArgs

    async def execute(self, args: _RepoArgs, ctx: ToolContext) -> dict[str, Any]:
        result = (await self._git(ctx, args.repo, "stash", "list")).check()
        entries = result.stdout.splitlines()
        return {
            "count": len(entries),
            "stashes": entries,
            "summary": "\n".join(entries) or "Nothing stashed.",
        }


# --------------------------------------------------------------------------- #
# Write operations
# --------------------------------------------------------------------------- #
class GitCommitTool(_GitTool):
    name = "commit"
    description = (
        "Stage files and create a commit. Show the user the diff and the message "
        "before calling this."
    )
    permissions = WRITE
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(_RepoArgs):
        message: str = Field(description="Commit message. First line is the subject.")
        paths: list[str] = Field(
            default_factory=list, description="Files to stage. Empty stages nothing new."
        )
        all_tracked: bool = Field(
            default=False, description="Stage every tracked file that changed (git commit -a)."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not args.message.strip():
            raise ToolExecutionError("a commit message is required")

        if args.paths:
            (await self._git(ctx, args.repo, "add", "--", *args.paths)).check()

        command = ["commit", "-m", args.message]
        if args.all_tracked:
            command.insert(1, "-a")

        result = await self._git(ctx, args.repo, *command)
        if not result.ok:
            if "nothing to commit" in result.stdout.lower():
                raise ToolExecutionError(
                    "nothing to commit — stage files with `paths`, or set all_tracked=true"
                )
            result.check()
        revision = (await self._git(ctx, args.repo, "rev-parse", "--short", "HEAD")).stdout.strip()
        return {
            "commit": revision,
            "message": args.message,
            "summary": f"Committed {revision}: {args.message.splitlines()[0]}",
        }


class GitPushTool(_GitTool):
    name = "push"
    description = (
        "Push commits to a remote. This publishes work to other people — always "
        "confirm the branch and remote first."
    )
    permissions = WRITE
    risk = RiskLevel.HIGH
    parallel_safe = False
    timeout = 180.0

    class Args(_RepoArgs):
        remote: str = "origin"
        branch: str | None = Field(default=None, description="Defaults to the current branch.")
        set_upstream: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        branch = args.branch or (
            await self._git(ctx, args.repo, "branch", "--show-current")
        ).stdout.strip()
        if not branch:
            raise ToolExecutionError("cannot determine the current branch (detached HEAD?)")

        command = ["push"]
        if args.set_upstream:
            command.append("-u")
        command += [args.remote, branch]
        result = (await self._git(ctx, args.repo, *command, timeout=180)).check()
        return {
            "remote": args.remote,
            "branch": branch,
            "output": result.output,
            "summary": f"Pushed {branch} to {args.remote}.",
        }


class GitPullTool(_GitTool):
    name = "pull"
    description = "Fetch and merge from a remote."
    permissions = WRITE
    risk = RiskLevel.HIGH
    parallel_safe = False
    timeout = 180.0

    class Args(_RepoArgs):
        remote: str = "origin"
        branch: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = ["pull", args.remote]
        if args.branch:
            command.append(args.branch)
        result = (await self._git(ctx, args.repo, *command, timeout=180)).check()
        return {"output": result.output, "summary": result.output[:500] or "Up to date."}


class GitBranchCreateTool(_GitTool):
    name = "create_branch"
    description = "Create a branch and switch to it."
    permissions = WRITE
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(_RepoArgs):
        name: str
        from_ref: str | None = Field(default=None, description="Base ref; defaults to HEAD.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        command = ["checkout", "-b", args.name]
        if args.from_ref:
            command.append(args.from_ref)
        (await self._git(ctx, args.repo, *command)).check()
        return f"Created and switched to branch {args.name}."


class GitStashTool(_GitTool):
    name = "stash"
    description = "Stash or restore uncommitted changes."
    permissions = WRITE
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(_RepoArgs):
        action: str = Field(default="push", description="'push', 'pop' or 'drop'.")
        message: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        if args.action not in ("push", "pop", "drop"):
            raise ToolExecutionError("action must be 'push', 'pop' or 'drop'")
        command = ["stash", args.action]
        if args.action == "push" and args.message:
            command += ["-m", args.message]
        result = (await self._git(ctx, args.repo, *command)).check()
        return result.output or f"Stash {args.action} done."


def _describe_status(code: str) -> str:
    return {
        "M": "modified", "A": "added", "D": "deleted", "R": "renamed",
        "C": "copied", "U": "unmerged", "T": "type changed",
    }.get(code, code)


def _parse_branch_line(line: str) -> tuple[str, int, int]:
    """Parse porcelain's ``## main...origin/main [ahead 2, behind 1]`` header."""
    if not line.startswith("##"):
        return ("unknown", 0, 0)
    body = line[2:].strip()
    name = body.split("...")[0].split()[0] if body else "unknown"
    ahead = behind = 0
    if "[" in body:
        tracking = body[body.index("[") + 1 : body.rindex("]")]
        for part in tracking.split(","):
            part = part.strip()
            if part.startswith("ahead "):
                ahead = int(part[6:])
            elif part.startswith("behind "):
                behind = int(part[7:])
    return (name, ahead, behind)


class GitSkill(Skill):
    """Source control, with reads and writes separately permissioned."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="git",
            description="Inspect and operate on git repositories: status, log, diff, "
            "blame, search, branches, commit, push.",
            version="1.0.0",
            permissions=frozenset({Permission.VCS_READ, Permission.VCS_WRITE}),
            examples=(
                "what have I changed?",
                "show me the last 10 commits",
                "who last touched this file?",
                "commit my changes with a sensible message",
            ),
            tags=("development", "git"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            GitStatusTool(),
            GitLogTool(),
            GitDiffTool(),
            GitBranchesTool(),
            GitShowTool(),
            GitBlameTool(),
            GitFileHistoryTool(),
            GitRemotesTool(),
            GitSearchTool(),
            GitStashListTool(),
            GitCommitTool(),
            GitPushTool(),
            GitPullTool(),
            GitBranchCreateTool(),
            GitStashTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        import shutil

        path = shutil.which("git")
        return (bool(path), f"git at {path}" if path else "git is not installed")


SKILL = GitSkill()

__all__ = ["SKILL", "GitSkill"]
