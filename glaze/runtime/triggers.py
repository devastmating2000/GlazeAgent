"""Initiative: noticing things without being asked.

Everything else in Glaze is reactive — you ask, it answers. An assistant that
only ever answers is a command line with better grammar. The substrate for
initiative was already here and unconnected: the event bus knows what happened,
the scheduler knows what time it is, and episodic memory knows what you usually
do. This joins them.

The design constraint is not "how do we act autonomously". It is **how do we
interrupt well**, because an assistant that interrupts badly gets muted, and a
muted assistant has no initiative at all. So:

* **Triggers propose, they never act.** A fired trigger produces a
  :class:`Suggestion` — a sentence, and optionally a prompt the user can accept.
  Nothing runs until a person says yes. A system that could silently take
  actions on a timer is a different product with a different risk profile.
* **Silence is the default.** Quiet hours, a per-trigger cooldown, a global rate
  limit, and a cap on how many suggestions can be outstanding. Every one of
  those exists to make the assistant say less.
* **Dismissal sticks.** Declining a suggestion suppresses that trigger for a
  long while; declining it repeatedly disables it. An assistant that re-asks a
  question you have already answered is worse than one that never asked.

A trigger fires on an event pattern, a schedule, or a predicate over state, and
every one of them is subject to the same silence rules.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Any

from glaze.core.events import EventBus
from glaze.core.lifecycle import BaseService
from glaze.core.types import JSONObject, new_id, utc_now
from glaze.core.utils.text import truncate
from glaze.observability.logging import get_logger

_log = get_logger("runtime.triggers")

#: How long a dismissed trigger stays quiet.
DISMISSAL_COOLDOWN = timedelta(hours=6)
#: Dismissals before a trigger is switched off entirely.
DISMISSALS_BEFORE_DISABLE = 3

Predicate = Callable[[dict[str, Any]], bool | Awaitable[bool]]
Render = Callable[[dict[str, Any]], str | Awaitable[str]]


class Urgency(str, Enum):
    """How much of the user's attention this is worth."""

    #: Mention it if they are already talking to you.
    PASSIVE = "passive"
    #: Worth surfacing on its own.
    NOTABLE = "notable"
    #: Worth interrupting for — a build broke, a disk is full.
    URGENT = "urgent"

    @property
    def interrupts(self) -> bool:
        return self is Urgency.URGENT


@dataclass(slots=True)
class Suggestion:
    """Something the assistant thinks is worth saying, unprompted."""

    text: str
    trigger: str
    urgency: Urgency = Urgency.NOTABLE
    #: What to run if the user accepts. None means this is information only.
    prompt: str | None = None
    id: str = field(default_factory=lambda: new_id("sug"))
    at: datetime = field(default_factory=utc_now)
    context: JSONObject = field(default_factory=dict)

    def render(self) -> str:
        return self.text + (f"\n  → say yes and I'll {self.prompt}" if self.prompt else "")

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "text": self.text,
            "trigger": self.trigger,
            "urgency": self.urgency.value,
            "prompt": self.prompt,
            "at": self.at.isoformat(),
        }


@dataclass
class Trigger:
    """A rule: when this happens, consider saying that."""

    name: str
    #: Event pattern (``tool.failed``, ``jobs.*``) this reacts to. Empty means
    #: it is evaluated on the periodic sweep instead.
    on: str = ""
    #: Extra condition over the event payload or the sweep context.
    when: Predicate | None = None
    #: The sentence to say. A callable receives the same context.
    say: str | Render = ""
    prompt: str | None = None
    urgency: Urgency = Urgency.NOTABLE
    #: Minimum gap between firings of this trigger.
    cooldown: timedelta = timedelta(minutes=30)
    enabled: bool = True
    description: str = ""

    # -- state ------------------------------------------------------------- #
    last_fired: datetime | None = field(default=None, compare=False)
    fire_count: int = field(default=0, compare=False)
    dismissals: int = field(default=0, compare=False)
    suppressed_until: datetime | None = field(default=None, compare=False)

    def ready(self, *, now: datetime | None = None) -> bool:
        moment = now or utc_now()
        if not self.enabled:
            return False
        if self.suppressed_until and moment < self.suppressed_until:
            return False
        return not (self.last_fired and moment - self.last_fired < self.cooldown)

    def dismiss(self, *, now: datetime | None = None) -> None:
        """The user said no. Say less, and eventually stop asking."""
        moment = now or utc_now()
        self.dismissals += 1
        self.suppressed_until = moment + DISMISSAL_COOLDOWN
        if self.dismissals >= DISMISSALS_BEFORE_DISABLE:
            self.enabled = False
            _log.info("trigger disabled after repeated dismissal", extra={"trigger": self.name})

    def to_dict(self) -> JSONObject:
        return {
            "name": self.name,
            "on": self.on,
            "description": self.description,
            "urgency": self.urgency.value,
            "enabled": self.enabled,
            "fired": self.fire_count,
            "dismissals": self.dismissals,
            "last_fired": self.last_fired.isoformat() if self.last_fired else None,
            "suppressed_until": (
                self.suppressed_until.isoformat() if self.suppressed_until else None
            ),
        }


@dataclass(slots=True)
class QuietHours:
    """When not to speak unprompted at all."""

    start: time = time(22, 0)
    end: time = time(8, 0)
    enabled: bool = True

    def active(self, moment: datetime | None = None) -> bool:
        if not self.enabled:
            return False
        current = (moment or datetime.now().astimezone()).time()
        if self.start <= self.end:
            return self.start <= current < self.end
        # The window wraps midnight, which is the normal case for sleep.
        return current >= self.start or current < self.end


class TriggerEngine(BaseService):
    """Evaluates triggers and collects what they propose.

    Holds suggestions rather than delivering them: the runtime decides when the
    user is interruptible, and this decides whether there is anything worth
    saying. Keeping those separate is what lets the same suggestion arrive as a
    spoken interruption, a line in the next reply, or nothing at all.
    """

    name = "triggers"

    def __init__(
        self,
        *,
        events: EventBus | None = None,
        quiet_hours: QuietHours | None = None,
        max_pending: int = 5,
        min_gap: timedelta = timedelta(minutes=5),
        sweep_interval: float = 300.0,
    ) -> None:
        super().__init__()
        self._events = events
        #: A master switch, separate from each trigger's own. Turning
        #: proactivity off in settings must not disable every rule
        #: individually, or turning it back on would forget which ones the
        #: user had silenced.
        self.enabled = True
        self.quiet_hours = quiet_hours or QuietHours()
        self.max_pending = max_pending
        self.min_gap = min_gap
        self.sweep_interval = sweep_interval
        self._triggers: dict[str, Trigger] = {}
        self._pending: list[Suggestion] = []
        self._history: list[Suggestion] = []
        self._last_suggestion: datetime | None = None
        self._subscription: Any = None
        self.context_provider: Callable[[], dict[str, Any]] | None = None

    # -- registration ------------------------------------------------------- #
    def add(self, trigger: Trigger) -> Trigger:
        self._triggers[trigger.name] = trigger
        return trigger

    def extend(self, triggers: Sequence[Trigger]) -> None:
        for trigger in triggers:
            self.add(trigger)

    def remove(self, name: str) -> bool:
        return self._triggers.pop(name, None) is not None

    def get(self, name: str) -> Trigger | None:
        return self._triggers.get(name)

    @property
    def triggers(self) -> list[Trigger]:
        return list(self._triggers.values())

    # -- silence rules -------------------------------------------------------- #
    def may_speak(self, urgency: Urgency, *, now: datetime | None = None) -> tuple[bool, str]:
        """Whether an unprompted suggestion is allowed right now, and why not.

        Urgency buys past the rate limit but not past quiet hours: a broken
        build at 3am is still not worth waking someone for.
        """
        moment = now or utc_now()
        if not self.enabled:
            return False, "proactivity is switched off"
        if self.quiet_hours.active():
            return False, "quiet hours"
        if len(self._pending) >= self.max_pending:
            return False, "too many suggestions already waiting"
        if (
            not urgency.interrupts
            and self._last_suggestion
            and moment - self._last_suggestion < self.min_gap
        ):
            return False, "too soon after the last one"
        return True, ""

    # -- evaluation ----------------------------------------------------------- #
    async def consider(self, trigger: Trigger, context: dict[str, Any]) -> Suggestion | None:
        """Evaluate one trigger and record what it proposes, if anything."""
        if not trigger.ready():
            return None
        if trigger.when is not None:
            try:
                verdict = trigger.when(context)
                if asyncio.iscoroutine(verdict):
                    verdict = await verdict
                if not verdict:
                    return None
            except Exception as exc:  # noqa: BLE001 - a broken rule must not stop the rest
                _log.warning(
                    "trigger predicate failed", extra={"trigger": trigger.name, "error": str(exc)}
                )
                return None

        allowed, reason = self.may_speak(trigger.urgency)
        if not allowed:
            _log.debug("suggestion withheld", extra={"trigger": trigger.name, "reason": reason})
            return None

        try:
            text = trigger.say(context) if callable(trigger.say) else trigger.say
            if asyncio.iscoroutine(text):
                text = await text
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "trigger render failed", extra={"trigger": trigger.name, "error": str(exc)}
            )
            return None
        if not str(text).strip():
            return None

        suggestion = Suggestion(
            text=str(text).strip(),
            trigger=trigger.name,
            urgency=trigger.urgency,
            prompt=trigger.prompt,
            context={k: truncate(str(v), 200) for k, v in list(context.items())[:8]},
        )
        trigger.last_fired = utc_now()
        trigger.fire_count += 1
        self._last_suggestion = suggestion.at
        self._pending.append(suggestion)
        self._history.append(suggestion)
        del self._history[:-100]

        _log.info("suggestion raised", extra={"trigger": trigger.name, "urgency": trigger.urgency.value})
        if self._events is not None:
            await self._events.emit(
                "trigger.suggestion", source="triggers", **suggestion.to_dict()
            )
        return suggestion

    async def on_event(self, event: Any) -> None:
        """Evaluate every trigger whose pattern matches this event."""
        name = getattr(event, "name", "")
        payload = dict(getattr(event, "payload", {}) or {})
        payload.setdefault("event", name)
        for trigger in self.triggers:
            if trigger.on and _matches(name, trigger.on):
                await self.consider(trigger, payload)

    async def sweep(self) -> list[Suggestion]:
        """Evaluate the triggers that watch state rather than events."""
        context = {}
        if self.context_provider is not None:
            with contextlib.suppress(Exception):
                context = dict(self.context_provider() or {})
        raised = []
        for trigger in self.triggers:
            if trigger.on:
                continue
            suggestion = await self.consider(trigger, context)
            if suggestion is not None:
                raised.append(suggestion)
        return raised

    # -- delivery -------------------------------------------------------------- #
    @property
    def pending(self) -> list[Suggestion]:
        return list(self._pending)

    def take(self, *, urgent_only: bool = False) -> list[Suggestion]:
        """Hand over the waiting suggestions and clear them."""
        if urgent_only:
            taken = [s for s in self._pending if s.urgency.interrupts]
            self._pending = [s for s in self._pending if not s.urgency.interrupts]
            return taken
        taken, self._pending = self._pending, []
        return taken

    def accept(self, suggestion_id: str) -> Suggestion | None:
        """The user said yes: hand back what to run."""
        found = next((s for s in self._pending if s.id == suggestion_id), None)
        if found is None:
            return None
        self._pending = [s for s in self._pending if s.id != suggestion_id]
        trigger = self._triggers.get(found.trigger)
        if trigger is not None:
            # Acceptance is evidence the rule is useful; forgive past dismissals.
            trigger.dismissals = 0
            trigger.suppressed_until = None
        return found

    def dismiss(self, suggestion_id: str) -> bool:
        found = next((s for s in self._pending if s.id == suggestion_id), None)
        if found is None:
            return False
        self._pending = [s for s in self._pending if s.id != suggestion_id]
        trigger = self._triggers.get(found.trigger)
        if trigger is not None:
            trigger.dismiss()
        return True

    def render(self) -> str:
        if not self._pending:
            return "Nothing to mention."
        return "\n".join(suggestion.render() for suggestion in self._pending)

    def to_dict(self) -> JSONObject:
        return {
            "triggers": [trigger.to_dict() for trigger in self.triggers],
            "pending": [suggestion.to_dict() for suggestion in self._pending],
            "quiet_hours": self.quiet_hours.active(),
        }

    # -- service ---------------------------------------------------------------- #
    async def _on_start(self) -> None:
        if self._events is not None:
            self._subscription = self._events.subscribe("*", self.on_event)
        self.spawn(self._sweep_loop(), name="trigger-sweep")

    async def _on_stop(self) -> None:
        if self._subscription is not None:
            with contextlib.suppress(Exception):
                self._subscription.cancel()
            self._subscription = None

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(self.sweep_interval)
            with contextlib.suppress(Exception):
                await self.sweep()


def _matches(name: str, pattern: str) -> bool:
    from fnmatch import fnmatch

    return fnmatch(name, pattern)


# --------------------------------------------------------------------------- #
# The triggers that ship
# --------------------------------------------------------------------------- #
def default_triggers() -> list[Trigger]:
    """A deliberately small starting set.

    Each one exists because the alternative is the user finding out later and
    worse. Nothing here fires on a schedule for its own sake — a trigger that
    says something every morning regardless of whether anything happened is the
    fastest way to teach someone to ignore you.
    """
    return [
        Trigger(
            name="job_failed",
            on="job.failed",
            say=lambda context: (
                f"The background job '{context.get('job', 'something')}' failed: "
                f"{truncate(str(context.get('error', 'no reason given')), 160)}"
            ),
            prompt="look into why it failed",
            urgency=Urgency.NOTABLE,
            cooldown=timedelta(minutes=5),
            description="A job you started in the background did not finish.",
        ),
        Trigger(
            name="job_finished",
            on="job.finished",
            say=lambda context: (
                f"'{context.get('job', 'the background job')}' finished"
                + (f": {truncate(str(context.get('summary', '')), 160)}"
                   if context.get("summary") else ".")
            ),
            urgency=Urgency.PASSIVE,
            cooldown=timedelta(minutes=1),
            description="Long-running work you asked for has completed.",
        ),
        Trigger(
            name="repeated_tool_failure",
            on="tool.finished",
            when=lambda context: not context.get("ok", True),
            say=lambda context: (
                f"{context.get('tool', 'a tool')} keeps failing: "
                f"{truncate(str(context.get('error', '')), 160)}"
            ),
            prompt="check what is wrong with it",
            urgency=Urgency.PASSIVE,
            cooldown=timedelta(hours=1),
            description="A capability is broken rather than merely unlucky.",
        ),
        Trigger(
            name="disk_almost_full",
            when=lambda context: float(context.get("disk_free_percent", 100)) < 8,
            say=lambda context: (
                f"Disk space is down to {context.get('disk_free_percent', '?')}% free. "
                "Things will start failing in ways that look unrelated."
            ),
            prompt="find what is using the space",
            urgency=Urgency.URGENT,
            cooldown=timedelta(hours=4),
            description="The disk is nearly full — the cause of many strange bugs.",
        ),
        Trigger(
            name="battery_critical",
            when=lambda context: (
                not context.get("plugged_in", True)
                and float(context.get("battery_percent", 100)) < 10
            ),
            say=lambda context: (
                f"Battery is at {context.get('battery_percent', '?')}% and not charging."
            ),
            urgency=Urgency.URGENT,
            cooldown=timedelta(minutes=20),
            description="The machine is about to turn itself off.",
        ),
        Trigger(
            name="uncommitted_work",
            when=lambda context: int(context.get("uncommitted_files", 0)) > 20,
            say=lambda context: (
                f"There are {context.get('uncommitted_files')} uncommitted files in "
                f"{context.get('repo', 'the repository')}."
            ),
            prompt="summarise what changed",
            urgency=Urgency.PASSIVE,
            cooldown=timedelta(hours=8),
            description="A lot of work is not yet committed anywhere.",
        ),
    ]


__all__ = [
    "DISMISSALS_BEFORE_DISABLE",
    "DISMISSAL_COOLDOWN",
    "QuietHours",
    "Suggestion",
    "Trigger",
    "TriggerEngine",
    "Urgency",
    "default_triggers",
]
