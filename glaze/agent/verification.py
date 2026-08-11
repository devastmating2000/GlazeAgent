"""Verification, confidence and uncertainty.

Three related jobs that all answer "should I stop now?":

* :class:`TaskVerifier` checks a finished run against the goal's acceptance
  criteria.  A tool returning ``ok`` proves the tool ran; it does not prove the
  user got what they asked for.
* :func:`estimate_confidence` turns the shape of a run — how many tools failed,
  whether anything was actually observed, how much hedging is in the answer —
  into a number, without a model call.
* :class:`UncertaintyPolicy` decides what to do with a low number: proceed,
  say so out loud, or stop and ask.  An assistant that guesses silently on a
  destructive action is the one that deletes the wrong folder.

The verifier costs a model call, so it runs only when the decision is open: a
plain question answered from one successful read does not need auditing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from glaze import prompts
from glaze.core.types import JSONObject, RiskLevel
from glaze.core.utils.text import truncate
from glaze.llm.base import ChatMessage
from glaze.observability.logging import get_logger

_log = get_logger("agent.verification")

#: Phrases that mean the model is not sure, however confidently phrased.
_HEDGES = (
    "i think",
    "probably",
    "might be",
    "may be",
    "not sure",
    "i'm unable",
    "i am unable",
    "i couldn't",
    "i could not",
    "seems like",
    "appears to",
    "assuming",
    "i believe",
    "unclear",
    "cannot confirm",
    "no idea",
)

#: Phrases that mean the model made something up rather than looked it up.
_FABRICATION_TELLS = (
    "as an ai",
    "i don't have access",
    "i do not have access",
    "you would need to",
    "you can check",
    "typically",
)


@dataclass(slots=True)
class Verdict:
    """The verifier's judgement on a finished run."""

    achieved: bool
    confidence: float = 0.5
    reason: str = ""
    unmet: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    next_step: str | None = None
    #: True when no model call was made — a heuristic pass, not an audit.
    heuristic: bool = False

    @property
    def trustworthy(self) -> bool:
        return self.achieved and self.confidence >= 0.6 and not self.unsupported

    def render(self) -> str:
        head = "verified" if self.achieved else "not achieved"
        parts = [f"{head} (confidence {self.confidence:.0%})"]
        if self.reason:
            parts.append(self.reason)
        if self.unmet:
            parts.append("unmet: " + "; ".join(self.unmet))
        if self.unsupported:
            parts.append("unsupported claims: " + "; ".join(self.unsupported))
        return " — ".join(parts)

    def to_dict(self) -> JSONObject:
        return {
            "achieved": self.achieved,
            "confidence": round(self.confidence, 2),
            "reason": self.reason,
            "unmet": self.unmet,
            "unsupported": self.unsupported,
            "next_step": self.next_step,
            "heuristic": self.heuristic,
        }


def estimate_confidence(
    answer: str,
    *,
    tool_calls: Sequence[Any] = (),
    iterations: int = 1,
    replanned: bool = False,
) -> float:
    """Score how much the run's own shape supports its answer, 0..1.

    Deliberately cheap and deliberately pessimistic.  It cannot know whether the
    answer is *correct*; it knows whether the run did the work that a correct
    answer would have required.

    ``tool_calls`` accepts anything with ``.ok`` — :class:`ToolInvocation` or a
    plain object in tests.
    """
    text = (answer or "").strip()
    if not text:
        return 0.0

    total = len(tool_calls)
    failures = sum(1 for call in tool_calls if not getattr(call, "ok", True))
    successes = total - failures

    # Start from whether the run grounded itself in observations at all.
    score = 0.55 if total == 0 else 0.75
    if successes:
        # Diminishing returns: the second successful lookup adds less than the first.
        score += min(0.15, 0.08 * successes)
    if failures:
        score -= min(0.4, 0.12 * failures)
        if successes == 0:
            score -= 0.15  # everything the run tried failed, yet it answered anyway

    lowered = text.lower()
    hedges = sum(1 for phrase in _HEDGES if phrase in lowered)
    score -= min(0.3, 0.1 * hedges)
    if total == 0 and any(tell in lowered for tell in _FABRICATION_TELLS):
        # Answering from priors while claiming no access is the classic tell.
        score -= 0.2

    if replanned:
        score -= 0.05
    if iterations > 6:
        score -= 0.05  # long flailing runs are less reliable than short direct ones
    if len(text) < 15 and total == 0:
        score -= 0.1

    return max(0.0, min(1.0, round(score, 3)))


@dataclass(slots=True)
class Clarification:
    """A question to put to the user instead of guessing."""

    question: str
    why: str = ""
    options: list[str] = field(default_factory=list)

    def render(self) -> str:
        text = self.question
        if self.options:
            text += "\n" + "\n".join(f"  {i + 1}. {opt}" for i, opt in enumerate(self.options))
        if self.why:
            text += f"\n({self.why})"
        return text

    def to_dict(self) -> JSONObject:
        return {"question": self.question, "why": self.why, "options": self.options}


class UncertaintyPolicy:
    """What to do when the agent is not sure.

    Two thresholds rather than one: below ``flag_below`` the answer is delivered
    with the uncertainty stated, and below ``ask_below`` the agent stops and
    asks.  The gap matters — always asking is as annoying as never asking.

    Risk shifts both thresholds up: being 70% sure is fine for "what's the
    weather" and not remotely fine for "delete this folder".
    """

    def __init__(self, *, ask_below: float = 0.35, flag_below: float = 0.6) -> None:
        self.ask_below = ask_below
        self.flag_below = flag_below

    def _thresholds(self, risk: RiskLevel) -> tuple[float, float]:
        bump = {
            RiskLevel.SAFE: -0.05,
            RiskLevel.LOW: 0.0,
            RiskLevel.MEDIUM: 0.1,
            RiskLevel.HIGH: 0.25,
            RiskLevel.CRITICAL: 0.35,
        }.get(risk, 0.0)
        return (
            min(0.9, self.ask_below + bump),
            min(0.95, self.flag_below + bump),
        )

    def should_ask(self, confidence: float, *, risk: RiskLevel = RiskLevel.LOW) -> bool:
        ask_below, _ = self._thresholds(risk)
        return confidence < ask_below

    def should_flag(self, confidence: float, *, risk: RiskLevel = RiskLevel.LOW) -> bool:
        ask_below, flag_below = self._thresholds(risk)
        return ask_below <= confidence < flag_below

    def qualify(self, answer: str, confidence: float, *, risk: RiskLevel = RiskLevel.LOW) -> str:
        """Prefix an answer with an honest caveat when the run warrants one."""
        if not self.should_flag(confidence, risk=risk):
            return answer
        return f"I'm not fully certain about this — {answer}"

    def clarification_for(self, goal: str, verdict: Verdict) -> Clarification | None:
        """Turn a failed verification into a question worth asking."""
        if verdict.achieved:
            return None
        if verdict.unmet:
            return Clarification(
                question=f"I couldn't confirm: {verdict.unmet[0]}. How would you like me to proceed?",
                why=verdict.reason or f"while working on: {truncate(goal, 80)}",
                options=verdict.unmet[1:4],
            )
        if verdict.next_step:
            return Clarification(
                question=f"Should I {verdict.next_step}?",
                why=verdict.reason,
            )
        return None


class TaskVerifier:
    """Audits a run against its goal before the answer reaches the user."""

    def __init__(
        self,
        llm: Any = None,
        *,
        assistant_name: str = "Glaze",
        enabled: bool = True,
    ) -> None:
        self._llm = llm
        self.assistant_name = assistant_name
        self.enabled = enabled

    def should_verify(
        self,
        *,
        criteria: Sequence[str],
        tool_calls: Sequence[Any],
        confidence: float,
    ) -> bool:
        """Spend a model call only when the outcome is genuinely in doubt."""
        if not self.enabled or self._llm is None:
            return False
        if criteria:
            return True
        failures = sum(1 for call in tool_calls if not getattr(call, "ok", True))
        if failures:
            return True
        return confidence < 0.7 and len(tool_calls) > 1

    async def verify(
        self,
        goal: str,
        answer: str,
        *,
        criteria: Sequence[str] = (),
        evidence: Sequence[Any] = (),
    ) -> Verdict:
        """Check the answer against the evidence.

        Falls back to :func:`estimate_confidence` when no LLM is wired or the
        model refuses to produce JSON — verification degrades to a heuristic
        rather than blocking the run.
        """
        heuristic = self._heuristic(goal, answer, criteria=criteria, evidence=evidence)
        if self._llm is None:
            return heuristic

        rendered = prompts.render(
            "verification",
            assistant_name=self.assistant_name,
            goal=truncate(goal, 400),
            criteria="\n".join(f"- {c}" for c in criteria) or "- The user's request is satisfied.",
            evidence=_render_evidence(evidence),
            answer=truncate(answer, 2000),
        )
        try:
            payload = await self._llm.complete_json(
                [ChatMessage.user(rendered)], role="reflection", retries=1
            )
        except Exception as exc:  # pragma: no cover - provider failure
            _log.debug("verification call failed: %s", exc)
            return heuristic
        if not isinstance(payload, dict):
            return heuristic

        return Verdict(
            achieved=bool(payload.get("achieved", heuristic.achieved)),
            confidence=_as_float(payload.get("confidence"), heuristic.confidence),
            reason=str(payload.get("reason", "")).strip(),
            unmet=_as_list(payload.get("unmet")),
            unsupported=_as_list(payload.get("unsupported")),
            next_step=(str(payload["next_step"]).strip() or None)
            if payload.get("next_step")
            else None,
        )

    def _heuristic(
        self,
        goal: str,
        answer: str,
        *,
        criteria: Sequence[str] = (),
        evidence: Sequence[Any] = (),
    ) -> Verdict:
        confidence = estimate_confidence(answer, tool_calls=evidence)
        failures = [call for call in evidence if not getattr(call, "ok", True)]
        achieved = bool(answer.strip()) and confidence >= 0.5
        reason = "no answer produced" if not answer.strip() else ""
        if failures and not reason:
            names = ", ".join(sorted({getattr(c, "name", "?") for c in failures}))
            reason = f"{len(failures)} tool call(s) failed ({names})"
        return Verdict(
            achieved=achieved,
            confidence=confidence,
            reason=reason or "no contradicting evidence",
            unmet=list(criteria) if not achieved else [],
            heuristic=True,
        )


def _render_evidence(evidence: Sequence[Any], *, limit: int = 12) -> str:
    if not evidence:
        return "(no tools were used — the answer came from the model alone)"
    lines = []
    for item in list(evidence)[-limit:]:
        name = getattr(item, "name", None) or getattr(item, "tool", "?")
        ok = getattr(item, "ok", True)
        output = getattr(item, "output", "") or getattr(item, "error", "")
        lines.append(f"- {name}: {'ok' if ok else 'FAILED'} — {truncate(str(output), 300)}")
    return "\n".join(lines)


def _as_float(value: Any, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def strip_hedges(text: str) -> str:
    """Remove leading hedging so a confident answer reads as one."""
    pattern = re.compile(r"^\s*(i think|i believe|probably|it seems|it appears)\b[,:]?\s*", re.I)
    return pattern.sub("", text, count=1)


__all__ = [
    "Clarification",
    "TaskVerifier",
    "UncertaintyPolicy",
    "Verdict",
    "estimate_confidence",
    "strip_hedges",
]
