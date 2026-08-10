"""Risk assessment and the allow / confirm / deny decision.

Every tool call passes through :meth:`SafetyPolicy.evaluate` before it runs.
The policy combines four independent signals:

1. **Granted permissions** — has the user enabled ``filesystem.write`` at all?
2. **Declared risk** — the tool's own :class:`~glaze.core.types.RiskLevel`.
3. **Argument inspection** — path sandboxing, shell command classification,
   recipient checks for email.  A "low risk" ``shell.run`` becomes CRITICAL when
   the command is ``rm -rf /``.
4. **User rules** — explicit allow/confirm/deny lists in configuration, which
   always take precedence.

The result is a :class:`Decision`.  Nothing else in the codebase decides whether
an action is safe; tools just declare what they need.
"""

from __future__ import annotations

import fnmatch
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from glaze.core.types import Permission, RiskLevel


class Verdict(str, Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(slots=True)
class Decision:
    """Outcome of a safety evaluation."""

    verdict: Verdict
    risk: RiskLevel
    reason: str = ""
    #: Human readable summary shown in the confirmation prompt.
    summary: str = ""
    matched_rule: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW

    @property
    def needs_confirmation(self) -> bool:
        return self.verdict is Verdict.CONFIRM

    @property
    def denied(self) -> bool:
        return self.verdict is Verdict.DENY

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "risk": self.risk.label,
            "reason": self.reason,
            "rule": self.matched_rule,
            **self.details,
        }


# --------------------------------------------------------------------------- #
# Shell command classification
# --------------------------------------------------------------------------- #
#: Commands that can destroy a machine or exfiltrate data. Always CRITICAL.
_CRITICAL_SHELL = [
    (re.compile(r"\brm\s+(-[a-zA-Z]*\s+)*-?[a-zA-Z]*[rf][a-zA-Z]*\s+/(?:\s|$)"), "recursive delete of /"),
    (re.compile(r"\brm\s+-rf?\s+(~|/\*|\$HOME)"), "recursive delete of home"),
    (re.compile(r"\bmkfs(\.[a-z0-9]+)?\b"), "filesystem format"),
    (re.compile(r"\bdd\b[^|]*\bof=/dev/"), "raw write to block device"),
    (re.compile(r">\s*/dev/(sd|nvme|hd)[a-z]"), "raw write to block device"),
    (re.compile(r":\(\)\s*\{.*\}\s*;?\s*:"), "fork bomb"),
    (re.compile(r"\b(shutdown|reboot|halt|poweroff)\b"), "power state change"),
    (re.compile(r"\bchmod\s+(-R\s+)?777\s+/(\s|$)"), "world-writable root"),
    (re.compile(r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba)?sh"), "pipe from network to shell"),
    (re.compile(r"\bdiskutil\s+(eraseDisk|eraseVolume)"), "disk erase"),
    (re.compile(r"\bformat\s+[a-z]:"), "disk format"),
    (re.compile(r"\bdel\s+/[sf]\s+"), "recursive delete"),
]

#: Commands with real but recoverable impact. HIGH → confirmation by default.
_HIGH_SHELL = [
    (re.compile(r"\b(sudo|doas|runas)\b"), "privilege escalation"),
    (re.compile(r"\b(apt|apt-get|yum|dnf|pacman|brew|choco|winget)\s+(install|remove|purge)"), "package management"),
    (re.compile(r"\bpip\s+(install|uninstall)"), "python package change"),
    (re.compile(r"\bnpm\s+(install|uninstall|publish)"), "node package change"),
    (re.compile(r"\bgit\s+(push|reset\s+--hard|clean\s+-[a-z]*f)"), "destructive git operation"),
    (re.compile(r"\bsystemctl\s+(start|stop|restart|disable|enable)"), "service control"),
    (re.compile(r"\bkill(all)?\b"), "process termination"),
    (re.compile(r"\bchown|chmod\b"), "permission change"),
    (re.compile(r"\brm\b"), "file deletion"),
    (re.compile(r"\bmv\b"), "file move"),
    (re.compile(r"\b(scp|rsync|ssh)\b"), "remote transfer"),
]

#: Read-only inspection commands that are safe to run unattended.
_SAFE_SHELL = {
    "ls", "pwd", "echo", "cat", "head", "tail", "wc", "date", "whoami", "hostname",
    "uname", "df", "du", "free", "uptime", "ps", "which", "env", "printenv", "id",
    "grep", "find", "stat", "file", "tree", "sort", "uniq", "cut", "awk", "sed",
    "python", "python3", "node", "git",
}


@dataclass
class PolicyRule:
    """A user-authored override, matched against ``skill.tool`` glob patterns."""

    pattern: str
    verdict: Verdict
    reason: str = "configured rule"

    def matches(self, tool_name: str) -> bool:
        return fnmatch.fnmatchcase(tool_name, self.pattern)


class SafetyPolicy:
    """Evaluates tool calls against permissions, sandboxes and user rules."""

    def __init__(
        self,
        *,
        granted_permissions: Iterable[Permission | str] = (),
        confirm_at: RiskLevel = RiskLevel.HIGH,
        deny_at: RiskLevel | None = None,
        allow_rules: Iterable[str] = (),
        confirm_rules: Iterable[str] = (),
        deny_rules: Iterable[str] = (),
        allowed_paths: Iterable[str | Path] = (),
        denied_paths: Iterable[str | Path] = (),
        shell_allowlist: Iterable[str] = (),
        shell_denylist: Iterable[str] = (),
        dry_run: bool = False,
    ) -> None:
        self.granted: set[Permission] = {Permission.parse(p) for p in granted_permissions}
        self.confirm_at = confirm_at
        self.deny_at = deny_at
        self.dry_run = dry_run
        self.rules: list[PolicyRule] = [
            *(PolicyRule(p, Verdict.DENY, "denied by configuration") for p in deny_rules),
            *(PolicyRule(p, Verdict.CONFIRM, "confirmation required by configuration") for p in confirm_rules),
            *(PolicyRule(p, Verdict.ALLOW, "auto-approved by configuration") for p in allow_rules),
        ]
        self.allowed_paths = [Path(p).expanduser().resolve() for p in allowed_paths]
        self.denied_paths = [Path(p).expanduser().resolve() for p in denied_paths]
        self.shell_allowlist = {c.strip() for c in shell_allowlist if c.strip()}
        self.shell_denylist = {c.strip() for c in shell_denylist if c.strip()}

    # -- permissions ------------------------------------------------------- #
    def grant(self, *permissions: Permission | str) -> None:
        for permission in permissions:
            self.granted.add(Permission.parse(permission))

    def revoke(self, *permissions: Permission | str) -> None:
        for permission in permissions:
            self.granted.discard(Permission.parse(permission))

    def has_permissions(self, required: Iterable[Permission]) -> tuple[bool, list[Permission]]:
        missing = [p for p in required if p not in self.granted]
        return (not missing, missing)

    # -- evaluation -------------------------------------------------------- #
    def evaluate(
        self,
        tool_name: str,
        *,
        risk: RiskLevel = RiskLevel.LOW,
        permissions: Iterable[Permission] = (),
        arguments: dict[str, Any] | None = None,
    ) -> Decision:
        """Decide whether ``tool_name`` may run with ``arguments``."""
        arguments = arguments or {}

        # 1. Explicit deny rules win over everything, including granted permissions.
        for rule in self.rules:
            if rule.verdict is Verdict.DENY and rule.matches(tool_name):
                return Decision(
                    Verdict.DENY, risk, rule.reason, matched_rule=rule.pattern,
                    summary=f"{tool_name} is blocked by policy",
                )

        # 2. Permission gate.
        ok, missing = self.has_permissions(permissions)
        if not ok:
            names = ", ".join(p.value for p in missing)
            return Decision(
                Verdict.DENY,
                risk,
                f"missing permission(s): {names}",
                summary=f"{tool_name} needs permission {names}",
                details={"missing_permissions": [p.value for p in missing]},
            )

        # 3. Argument inspection can escalate the declared risk.
        effective_risk, escalation = self._inspect_arguments(tool_name, risk, arguments)
        if escalation and escalation.verdict is Verdict.DENY:
            return escalation

        # 4. Explicit allow rules bypass the risk threshold (but not sandboxes).
        for rule in self.rules:
            if rule.verdict is Verdict.ALLOW and rule.matches(tool_name):
                return Decision(
                    Verdict.ALLOW, effective_risk, rule.reason, matched_rule=rule.pattern
                )
        for rule in self.rules:
            if rule.verdict is Verdict.CONFIRM and rule.matches(tool_name):
                return Decision(
                    Verdict.CONFIRM,
                    effective_risk,
                    rule.reason,
                    matched_rule=rule.pattern,
                    summary=escalation.summary if escalation else f"run {tool_name}",
                )

        # 5. Risk thresholds.
        if self.deny_at is not None and effective_risk >= self.deny_at:
            return Decision(
                Verdict.DENY,
                effective_risk,
                f"risk {effective_risk.label} is at or above the deny threshold",
                summary=escalation.summary if escalation else f"run {tool_name}",
            )
        if effective_risk >= self.confirm_at or self.dry_run:
            return Decision(
                Verdict.CONFIRM,
                effective_risk,
                escalation.reason if escalation else f"{effective_risk.label} risk action",
                summary=escalation.summary if escalation else f"run {tool_name}",
                details=escalation.details if escalation else {},
            )
        return Decision(Verdict.ALLOW, effective_risk, "within automatic risk budget")

    # -- argument inspection ----------------------------------------------- #
    def _inspect_arguments(
        self, tool_name: str, risk: RiskLevel, arguments: dict[str, Any]
    ) -> tuple[RiskLevel, Decision | None]:
        """Escalate risk (and optionally short-circuit) based on the arguments.

        Returns ``(effective_risk, decision_or_none)``.  A returned decision is
        either a hard DENY (sandbox violation, destructive command) or a richer
        CONFIRM carrying a human-readable summary for the approval prompt.
        """
        effective = risk

        # --- shell commands ------------------------------------------------
        command = arguments.get("command") or arguments.get("cmd")
        if isinstance(command, str) and command.strip():
            shell_risk, reason = self.classify_command(command)
            effective = max(effective, shell_risk)
            gate = self._shell_gate(command, effective, reason)
            if gate is not None:
                return effective, gate
            if effective >= self.confirm_at:
                return effective, Decision(
                    Verdict.CONFIRM,
                    effective,
                    reason or "shell command",
                    summary=f"run shell command: {command[:200]}",
                    details={"command": command},
                )
            return effective, None

        # --- filesystem sandboxing ----------------------------------------
        candidates: list[str] = []
        for key in ("path", "source", "destination", "target", "directory", "file", "dest"):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                candidates.append(value)
        maybe_list = arguments.get("paths")
        if isinstance(maybe_list, list):
            candidates.extend(v for v in maybe_list if isinstance(v, str))

        for candidate in candidates:
            violation = self.check_path(candidate)
            if violation is not None:
                return effective, violation

        # --- deletions -----------------------------------------------------
        if tool_name.endswith(("delete", "remove", "trash")):
            if arguments.get("recursive"):
                effective = max(effective, RiskLevel.HIGH)
            if effective >= self.confirm_at:
                target = arguments.get("path") or arguments.get("paths") or "?"
                return effective, Decision(
                    Verdict.CONFIRM,
                    effective,
                    "deletion is not reversible",
                    summary=f"delete {target}",
                    details={"target": str(target)},
                )

        return effective, None

    def _shell_gate(self, command: str, risk: RiskLevel, reason: str) -> Decision | None:
        """Apply explicit shell allow/deny lists (checked on the base binary)."""
        binary = _base_command(command)
        if binary and binary in self.shell_denylist:
            return Decision(
                Verdict.DENY,
                risk,
                f"command {binary!r} is on the denylist",
                summary=f"run {command[:120]}",
                details={"command": command},
            )
        if self.shell_allowlist and binary not in self.shell_allowlist:
            return Decision(
                Verdict.DENY,
                risk,
                f"command {binary!r} is not on the shell allowlist",
                summary=f"run {command[:120]}",
                details={"command": command, "allowlist": sorted(self.shell_allowlist)},
            )
        if risk >= RiskLevel.CRITICAL:
            return Decision(
                Verdict.DENY,
                risk,
                f"refusing destructive command ({reason})",
                summary=f"run {command[:120]}",
                details={"command": command},
            )
        return None

    @staticmethod
    def classify_command(command: str) -> tuple[RiskLevel, str]:
        """Classify a shell command's blast radius.

        Returns ``(risk, reason)``.  Chained commands (``&&``, ``;``, ``|``) are
        classified by their most dangerous segment, so
        ``ls && rm -rf /`` is CRITICAL, not SAFE.
        """
        text = command.strip()
        if not text:
            return RiskLevel.SAFE, "empty command"

        for pattern, reason in _CRITICAL_SHELL:
            if pattern.search(text):
                return RiskLevel.CRITICAL, reason

        segments = [s.strip() for s in re.split(r"&&|\|\||;|\|", text) if s.strip()]
        worst = RiskLevel.SAFE
        worst_reason = "read-only command"
        for segment in segments:
            for pattern, reason in _HIGH_SHELL:
                if pattern.search(segment):
                    if worst < RiskLevel.HIGH:
                        worst, worst_reason = RiskLevel.HIGH, reason
                    break
            else:
                binary = _base_command(segment)
                if binary in _SAFE_SHELL:
                    continue
                if worst < RiskLevel.MEDIUM:
                    worst, worst_reason = RiskLevel.MEDIUM, f"unrecognised command {binary!r}"
        return worst, worst_reason

    def check_path(self, path: str | Path) -> Decision | None:
        """Return a DENY decision if ``path`` escapes the configured sandbox."""
        try:
            resolved = Path(path).expanduser().resolve()
        except (OSError, RuntimeError):
            return None

        for denied in self.denied_paths:
            if resolved == denied or _is_within(resolved, denied):
                return Decision(
                    Verdict.DENY,
                    RiskLevel.HIGH,
                    f"path {resolved} is inside a denied directory ({denied})",
                    summary=f"access {resolved}",
                    details={"path": str(resolved), "denied_root": str(denied)},
                )

        if self.allowed_paths and not any(
            resolved == allowed or _is_within(resolved, allowed) for allowed in self.allowed_paths
        ):
            return Decision(
                Verdict.DENY,
                RiskLevel.HIGH,
                f"path {resolved} is outside the allowed workspace",
                summary=f"access {resolved}",
                details={
                    "path": str(resolved),
                    "allowed_roots": [str(p) for p in self.allowed_paths],
                },
            )
        return None

    def describe(self) -> dict[str, Any]:
        """Snapshot for ``glaze config show`` / ``glaze doctor``."""
        return {
            "granted_permissions": sorted(p.value for p in self.granted),
            "confirm_at": self.confirm_at.label,
            "deny_at": self.deny_at.label if self.deny_at else None,
            "rules": [(r.pattern, r.verdict.value) for r in self.rules],
            "allowed_paths": [str(p) for p in self.allowed_paths],
            "denied_paths": [str(p) for p in self.denied_paths],
            "shell_allowlist": sorted(self.shell_allowlist),
            "shell_denylist": sorted(self.shell_denylist),
            "dry_run": self.dry_run,
        }


def _base_command(command: str) -> str:
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split()
    for part in parts:
        if "=" in part and not part.startswith("-"):
            continue  # leading VAR=value assignments
        return Path(part).name
    return ""


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


__all__ = ["Decision", "PolicyRule", "SafetyPolicy", "Verdict"]
