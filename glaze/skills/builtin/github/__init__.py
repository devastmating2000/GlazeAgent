"""GitHub, over the public REST API.

Works unauthenticated for public repositories — enough for "what's in this
project?" and "are there open issues?". Setting ``skills.settings.github.token``
raises the rate limit from 60 to 5,000 requests an hour and unlocks private
repositories.

Read-only by design. Creating issues and pull requests changes other people's
projects; that belongs behind a deliberate decision, not a tool call.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.http import HttpClient
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.text import truncate
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

API = "https://api.github.com"
REPO_PATTERN = re.compile(r"(?:github\.com[/:])?([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


def _split_repo(value: str) -> tuple[str, str]:
    """Accept ``owner/repo``, a full URL, or an SSH remote."""
    match = REPO_PATTERN.search(value.strip())
    if not match:
        raise ToolExecutionError(
            f"{value!r} is not a repository reference — use 'owner/repo' or a GitHub URL"
        )
    return match.group(1), match.group(2)


class GitHubClient:
    """Thin REST client with helpful rate-limit and 404 messages."""

    def __init__(self, http: Any, token: str | None) -> None:
        self._http = http
        self._token = token

    @property
    def authenticated(self) -> bool:
        return bool(self._token)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def get(self, path: str, **params: Any) -> Any:
        response = await self._http.get(
            f"{API}{path}", params=params or None, headers=self._headers(), timeout=25
        )
        if response.status == 404:
            raise ToolExecutionError(
                f"{path} not found. It may be private — set "
                "skills.settings.github.token to access private repositories."
            )
        if response.status == 403 and "rate limit" in response.text.lower():
            raise ToolExecutionError(
                "GitHub rate limit exceeded. Unauthenticated requests are capped at "
                "60/hour; set skills.settings.github.token to raise it to 5,000."
            )
        if response.status == 401:
            raise ToolExecutionError("GitHub rejected the token (401). Check it is still valid.")
        if not response.ok:
            raise ToolExecutionError(f"GitHub API error {response.status}: {response.text[:200]}")
        return response.json()


class _GitHubTool(Tool):
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("github", "development")

    def __init__(self, client: GitHubClient) -> None:
        super().__init__()
        self.client = client


class RepoInfoTool(_GitHubTool):
    name = "repo"
    description = (
        "Overview of a repository: description, language, stars, licence, "
        "activity and open issue count."
    )
    examples = ("what is anthropics/anthropic-sdk-python?", "how popular is this repo?")

    class Args(ToolArgs):
        repo: str = Field(description="'owner/repo' or a GitHub URL.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        owner, name = _split_repo(args.repo)
        data = await self.client.get(f"/repos/{owner}/{name}")
        return {
            "full_name": data.get("full_name"),
            "description": data.get("description"),
            "language": data.get("language"),
            "stars": data.get("stargazers_count"),
            "forks": data.get("forks_count"),
            "open_issues": data.get("open_issues_count"),
            "licence": (data.get("license") or {}).get("spdx_id"),
            "default_branch": data.get("default_branch"),
            "created_at": data.get("created_at"),
            "pushed_at": data.get("pushed_at"),
            "archived": data.get("archived"),
            "homepage": data.get("homepage"),
            "topics": data.get("topics", []),
            "summary": (
                f"{data.get('full_name')} — {data.get('description') or 'no description'}\n"
                f"{data.get('stargazers_count'):,} stars, {data.get('forks_count'):,} forks, "
                f"{data.get('open_issues_count')} open issues\n"
                f"{data.get('language') or 'unknown language'}, "
                f"{(data.get('license') or {}).get('spdx_id') or 'no licence'}, "
                f"last pushed {(data.get('pushed_at') or '')[:10]}"
                + ("\n⚠ This repository is archived." if data.get("archived") else "")
            ),
        }


class ListIssuesTool(_GitHubTool):
    name = "issues"
    description = "List issues on a repository, newest first."
    examples = ("what issues are open on this repo?",)

    class Args(ToolArgs):
        repo: str
        state: Literal["open", "closed", "all"] = "open"
        labels: str | None = Field(default=None, description="Comma-separated label names.")
        limit: int = Field(default=15, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        owner, name = _split_repo(args.repo)
        data = await self.client.get(
            f"/repos/{owner}/{name}/issues",
            state=args.state,
            labels=args.labels,
            per_page=args.limit,
        )
        # The issues endpoint includes pull requests; they are asked for separately.
        issues = [
            {
                "number": i["number"],
                "title": i["title"],
                "state": i["state"],
                "author": (i.get("user") or {}).get("login"),
                "labels": [label["name"] for label in i.get("labels", [])],
                "comments": i.get("comments"),
                "created_at": i.get("created_at"),
                "url": i.get("html_url"),
            }
            for i in data
            if "pull_request" not in i
        ]
        return {
            "repo": f"{owner}/{name}",
            "count": len(issues),
            "issues": issues,
            "summary": "\n".join(
                f"#{i['number']} {i['title']}"
                + (f"  [{', '.join(i['labels'])}]" if i["labels"] else "")
                for i in issues
            )
            or f"No {args.state} issues.",
        }


class ListPullRequestsTool(_GitHubTool):
    name = "pull_requests"
    description = "List pull requests on a repository."

    class Args(ToolArgs):
        repo: str
        state: Literal["open", "closed", "all"] = "open"
        limit: int = Field(default=15, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        owner, name = _split_repo(args.repo)
        data = await self.client.get(
            f"/repos/{owner}/{name}/pulls", state=args.state, per_page=args.limit
        )
        pulls = [
            {
                "number": p["number"],
                "title": p["title"],
                "state": p["state"],
                "author": (p.get("user") or {}).get("login"),
                "draft": p.get("draft"),
                "branch": (p.get("head") or {}).get("ref"),
                "created_at": p.get("created_at"),
                "url": p.get("html_url"),
            }
            for p in data
        ]
        return {
            "repo": f"{owner}/{name}",
            "count": len(pulls),
            "pull_requests": pulls,
            "summary": "\n".join(
                f"#{p['number']} {p['title']}" + ("  (draft)" if p["draft"] else "")
                for p in pulls
            )
            or f"No {args.state} pull requests.",
        }


class IssueDetailTool(_GitHubTool):
    name = "issue"
    description = "Read one issue or pull request, with its body and recent comments."

    class Args(ToolArgs):
        repo: str
        number: int = Field(ge=1)
        comments: int = Field(default=5, ge=0, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        owner, name = _split_repo(args.repo)
        issue = await self.client.get(f"/repos/{owner}/{name}/issues/{args.number}")
        discussion = []
        if args.comments and issue.get("comments"):
            raw = await self.client.get(
                f"/repos/{owner}/{name}/issues/{args.number}/comments", per_page=args.comments
            )
            discussion = [
                {
                    "author": (c.get("user") or {}).get("login"),
                    "created_at": c.get("created_at"),
                    "body": truncate(c.get("body") or "", 800),
                }
                for c in raw
            ]
        return {
            "number": issue["number"],
            "title": issue["title"],
            "state": issue["state"],
            "author": (issue.get("user") or {}).get("login"),
            "labels": [label["name"] for label in issue.get("labels", [])],
            "body": truncate(issue.get("body") or "", 4000),
            "comments": discussion,
            "url": issue.get("html_url"),
            "summary": f"#{issue['number']} {issue['title']} ({issue['state']})\n"
            f"by {(issue.get('user') or {}).get('login')}\n\n"
            + truncate(issue.get("body") or "(no description)", 1500),
        }


class SearchReposTool(_GitHubTool):
    name = "search_repos"
    description = "Search GitHub for repositories, sorted by stars."
    examples = ("find a python library for pdf parsing",)

    class Args(ToolArgs):
        query: str = Field(description="Supports GitHub qualifiers, e.g. 'language:python'.")
        limit: int = Field(default=10, ge=1, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.get(
            "/search/repositories", q=args.query, sort="stars", order="desc", per_page=args.limit
        )
        repos = [
            {
                "full_name": r["full_name"],
                "description": r.get("description"),
                "stars": r.get("stargazers_count"),
                "language": r.get("language"),
                "url": r.get("html_url"),
                "updated_at": r.get("updated_at"),
            }
            for r in data.get("items", [])
        ]
        return {
            "query": args.query,
            "total": data.get("total_count"),
            "results": repos,
            "summary": "\n".join(
                f"{r['full_name']} ★{r['stars']:,} — {truncate(r['description'] or '', 90)}"
                for r in repos
            )
            or "No repositories found.",
        }


class SearchCodeTool(_GitHubTool):
    name = "search_code"
    description = (
        "Search code across GitHub. Needs a token — the code search API rejects "
        "unauthenticated requests."
    )

    class Args(ToolArgs):
        query: str = Field(description="e.g. 'ToolExecutor repo:owner/name'")
        limit: int = Field(default=10, ge=1, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not self.client.authenticated:
            raise ToolExecutionError(
                "GitHub code search requires authentication. Set "
                "skills.settings.github.token in your config."
            )
        data = await self.client.get("/search/code", q=args.query, per_page=args.limit)
        hits = [
            {
                "repo": (item.get("repository") or {}).get("full_name"),
                "path": item.get("path"),
                "url": item.get("html_url"),
            }
            for item in data.get("items", [])
        ]
        return {
            "query": args.query,
            "total": data.get("total_count"),
            "results": hits,
            "summary": "\n".join(f"{h['repo']}: {h['path']}" for h in hits) or "No matches.",
        }


class ReleasesTool(_GitHubTool):
    name = "releases"
    description = "Recent releases of a repository, with their notes."
    examples = ("what's new in the latest release?",)

    class Args(ToolArgs):
        repo: str
        limit: int = Field(default=5, ge=1, le=30)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        owner, name = _split_repo(args.repo)
        data = await self.client.get(f"/repos/{owner}/{name}/releases", per_page=args.limit)
        releases = [
            {
                "tag": r.get("tag_name"),
                "name": r.get("name"),
                "published_at": r.get("published_at"),
                "prerelease": r.get("prerelease"),
                "notes": truncate(r.get("body") or "", 1200),
                "url": r.get("html_url"),
            }
            for r in data
        ]
        if not releases:
            return {"repo": f"{owner}/{name}", "releases": [], "summary": "No releases published."}
        latest = releases[0]
        return {
            "repo": f"{owner}/{name}",
            "count": len(releases),
            "releases": releases,
            "summary": f"Latest: {latest['tag']} ({(latest['published_at'] or '')[:10]})\n\n"
            + latest["notes"],
        }


class UserTool(_GitHubTool):
    name = "user"
    description = "Public profile of a GitHub user or organisation."

    class Args(ToolArgs):
        username: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.get(f"/users/{args.username.strip().lstrip('@')}")
        return {
            "login": data.get("login"),
            "name": data.get("name"),
            "bio": data.get("bio"),
            "company": data.get("company"),
            "location": data.get("location"),
            "public_repos": data.get("public_repos"),
            "followers": data.get("followers"),
            "created_at": data.get("created_at"),
            "url": data.get("html_url"),
            "summary": f"{data.get('name') or data.get('login')} (@{data.get('login')})\n"
            f"{data.get('bio') or ''}\n"
            f"{data.get('public_repos')} public repos, {data.get('followers'):,} followers",
        }


class RepoContentsTool(_GitHubTool):
    name = "file"
    description = "Read a file from a repository without cloning it."

    class Args(ToolArgs):
        repo: str
        path: str = Field(description="Path within the repository.")
        ref: str | None = Field(default=None, description="Branch, tag or commit.")
        max_chars: int = Field(default=8000, ge=200, le=100000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import base64

        owner, name = _split_repo(args.repo)
        data = await self.client.get(
            f"/repos/{owner}/{name}/contents/{args.path.lstrip('/')}", ref=args.ref
        )
        if isinstance(data, list):
            entries = [{"name": e["name"], "type": e["type"], "size": e.get("size")} for e in data]
            return {
                "path": args.path,
                "is_directory": True,
                "entries": entries,
                "summary": "\n".join(
                    f"{'📁' if e['type'] == 'dir' else '  '} {e['name']}" for e in entries[:60]
                ),
            }
        try:
            content = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
        except (ValueError, TypeError) as exc:
            raise ToolExecutionError(f"could not decode {args.path} (is it binary?)") from exc
        return {
            "path": args.path,
            "size": data.get("size"),
            "content": truncate(content, args.max_chars),
            "truncated": len(content) > args.max_chars,
            "url": data.get("html_url"),
            "summary": truncate(content, min(args.max_chars, 3000)),
        }


class RepoCommitsTool(_GitHubTool):
    name = "commits"
    description = "Recent commits on a repository branch."

    class Args(ToolArgs):
        repo: str
        branch: str | None = None
        limit: int = Field(default=15, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        owner, name = _split_repo(args.repo)
        data = await self.client.get(
            f"/repos/{owner}/{name}/commits", sha=args.branch, per_page=args.limit
        )
        commits = [
            {
                "sha": c["sha"][:8],
                "message": (c.get("commit") or {}).get("message", "").splitlines()[0],
                "author": ((c.get("commit") or {}).get("author") or {}).get("name"),
                "date": ((c.get("commit") or {}).get("author") or {}).get("date", "")[:10],
                "url": c.get("html_url"),
            }
            for c in data
        ]
        return {
            "repo": f"{owner}/{name}",
            "count": len(commits),
            "commits": commits,
            "summary": "\n".join(
                f"{c['sha']} {c['date']} {c['author']}: {c['message']}" for c in commits
            )
            or "No commits.",
        }


class GitHubSkill(Skill):
    """Read GitHub without leaving the terminal."""

    def __init__(self) -> None:
        super().__init__()
        self._client: GitHubClient | None = None
        self._http: Any = None
        self._owns_http = False

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="github",
            description="Inspect repositories, issues, pull requests, releases, "
            "files and commits on GitHub.",
            version="1.0.0",
            permissions=frozenset({Permission.NETWORK}),
            examples=(
                "what is this repo about?",
                "any open issues on owner/name?",
                "what's in the latest release?",
            ),
            tags=("development", "github", "network"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._http = ctx.http or HttpClient(timeout=30)
        self._owns_http = ctx.http is None
        token = self.settings.get("token")
        if token:
            from glaze.safety.redaction import register_secret

            register_secret(str(token))
        self._client = GitHubClient(self._http, str(token) if token else None)

    def build_tools(self) -> Sequence[Tool]:
        assert self._client is not None  # noqa: S101
        return [
            RepoInfoTool(self._client),
            ListIssuesTool(self._client),
            ListPullRequestsTool(self._client),
            IssueDetailTool(self._client),
            SearchReposTool(self._client),
            SearchCodeTool(self._client),
            ReleasesTool(self._client),
            UserTool(self._client),
            RepoContentsTool(self._client),
            RepoCommitsTool(self._client),
        ]

    async def teardown(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()

    async def health(self) -> tuple[bool, str]:
        if self._client is None:
            return False, "not initialised"
        if self._client.authenticated:
            return True, "authenticated (5,000 requests/hour)"
        return True, "unauthenticated (60 requests/hour; set skills.settings.github.token)"


SKILL = GitHubSkill()

__all__ = ["SKILL", "GitHubSkill"]
