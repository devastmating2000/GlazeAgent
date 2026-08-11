"""A local address book.

This holds other people's personal details, so it is the one local store that is
**not** granted by default: ``contacts`` must be enabled explicitly. Everything
stays on this machine — there is no sync, no upload, and no third party.

Records export as vCard 3.0, so the address book can be imported into a phone or
mail client whenever the user wants it elsewhere.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.builtin._store import JsonStore, match_text, resolve_store_path
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")

SEARCH_FIELDS = ("name", "email", "phone", "company", "role", "notes", "tags")


def _render(contact: dict[str, Any]) -> str:
    parts = [contact.get("name", "(unnamed)")]
    if contact.get("company"):
        parts.append(f"— {contact['company']}")
    detail = ", ".join(filter(None, (contact.get("email"), contact.get("phone"))))
    return f"{' '.join(parts)}" + (f"\n    {detail}" if detail else "")


def _to_vcard(contact: dict[str, Any]) -> str:
    name = contact.get("name", "")
    surname, _, given = name.rpartition(" ")
    lines = [
        "BEGIN:VCARD",
        "VERSION:3.0",
        f"FN:{name}",
        f"N:{surname};{given};;;" if surname else f"N:{given};;;;",
    ]
    if contact.get("email"):
        lines.append(f"EMAIL;TYPE=INTERNET:{contact['email']}")
    if contact.get("phone"):
        lines.append(f"TEL;TYPE=CELL:{contact['phone']}")
    if contact.get("company"):
        lines.append(f"ORG:{contact['company']}")
    if contact.get("role"):
        lines.append(f"TITLE:{contact['role']}")
    if contact.get("address"):
        lines.append(f"ADR;TYPE=HOME:;;{contact['address']};;;;")
    if contact.get("birthday"):
        lines.append(f"BDAY:{contact['birthday']}")
    if contact.get("notes"):
        lines.append("NOTE:" + contact["notes"].replace("\n", "\\n"))
    lines.append("END:VCARD")
    return "\r\n".join(lines)


class _ContactTool(Tool):
    permissions = frozenset({Permission.CONTACTS})
    tags = ("contacts", "personal")

    def __init__(self, store: JsonStore) -> None:
        super().__init__()
        self.store = store


class AddContactTool(_ContactTool):
    name = "add"
    description = "Add someone to the address book."
    risk = RiskLevel.LOW
    examples = ("save Ana's number", "add my dentist to contacts")

    class Args(ToolArgs):
        name: str
        email: str | None = None
        phone: str | None = None
        company: str | None = None
        role: str | None = None
        address: str | None = None
        birthday: str | None = Field(default=None, description="YYYY-MM-DD.")
        notes: str = ""
        tags: list[str] = Field(default_factory=list)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not args.name.strip():
            raise ToolExecutionError("a contact needs a name")
        if args.email and not EMAIL_RE.match(args.email.strip()):
            raise ToolExecutionError(f"{args.email!r} does not look like an email address")

        existing = [
            c
            for c in await self.store.all()
            if c.get("name", "").lower() == args.name.strip().lower()
        ]
        contact = await self.store.add(
            {
                "name": args.name.strip(),
                "email": (args.email or "").strip() or None,
                "phone": (args.phone or "").strip() or None,
                "company": args.company,
                "role": args.role,
                "address": args.address,
                "birthday": args.birthday,
                "notes": args.notes,
                "tags": [t.strip().lstrip("#") for t in args.tags if t.strip()],
            }
        )
        note = (
            f"\nNote: {len(existing)} other contact(s) already have this name."
            if existing
            else ""
        )
        return {**contact, "summary": f"Added {contact['name']} ({contact['id']}).{note}"}


class ListContactsTool(_ContactTool):
    name = "list"
    description = "List saved contacts, alphabetically."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        tag: str | None = None
        limit: int = Field(default=50, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        contacts = await self.store.all()
        if args.tag:
            needle = args.tag.lstrip("#").lower()
            contacts = [c for c in contacts if needle in [t.lower() for t in c.get("tags", [])]]
        contacts.sort(key=lambda c: str(c.get("name", "")).lower())
        shown = contacts[: args.limit]
        return {
            "count": len(contacts),
            "contacts": shown,
            "summary": "\n".join(_render(c) for c in shown) or "No contacts saved.",
        }


class FindContactTool(_ContactTool):
    name = "find"
    description = (
        "Search contacts by name, email, phone, company or note. Use this before "
        "saying you do not have someone's details."
    )
    risk = RiskLevel.SAFE
    examples = ("what's Ana's phone number?", "who works at Acme?")

    class Args(ToolArgs):
        query: str
        limit: int = Field(default=10, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        matches = [
            c for c in await self.store.all() if match_text(c, args.query, SEARCH_FIELDS)
        ]
        return {
            "query": args.query,
            "count": len(matches),
            "contacts": matches[: args.limit],
            "summary": "\n".join(_render(c) for c in matches[: args.limit])
            or f"No contact matches {args.query!r}.",
        }


class UpdateContactTool(_ContactTool):
    name = "update"
    description = "Change a contact's details."
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        id: str
        name: str | None = None
        email: str | None = None
        phone: str | None = None
        company: str | None = None
        role: str | None = None
        address: str | None = None
        birthday: str | None = None
        notes: str | None = None
        tags: list[str] | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.email and not EMAIL_RE.match(args.email.strip()):
            raise ToolExecutionError(f"{args.email!r} does not look like an email address")
        changes = args.model_dump(exclude={"id"}, exclude_none=True)
        if "tags" in changes:
            changes["tags"] = [t.strip().lstrip("#") for t in changes["tags"]]
        updated = await self.store.update(args.id, changes)
        return {**updated, "summary": f"Updated {updated['name']}."}


class DeleteContactTool(_ContactTool):
    name = "delete"
    description = "Remove someone from the address book. Not reversible."
    risk = RiskLevel.HIGH

    class Args(ToolArgs):
        id: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        contact = await self.store.get(args.id)
        if contact is None:
            raise ToolExecutionError(f"no contact with id {args.id!r}")
        await self.store.delete(args.id)
        return f"Removed {contact.get('name')} from contacts."


class ExportContactsTool(_ContactTool):
    name = "export"
    description = (
        "Export contacts as vCard 3.0, which every phone and mail client can "
        "import. Writes a .vcf file."
    )
    permissions = frozenset({Permission.CONTACTS, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        path: str = Field(description="Where to write the .vcf file.")
        query: str | None = Field(default=None, description="Only matching contacts.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        contacts = await self.store.all()
        if args.query:
            contacts = [c for c in contacts if match_text(c, args.query, SEARCH_FIELDS)]
        if not contacts:
            raise ToolExecutionError("no contacts to export")

        destination = ctx.resolve_path(args.path)
        body = "\r\n".join(_to_vcard(c) for c in contacts) + "\r\n"

        def _write() -> None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(body, encoding="utf-8")

        await to_thread(_write)
        return {
            "path": str(destination),
            "exported": len(contacts),
            "summary": f"Exported {len(contacts)} contact(s) to {destination}.",
        }


class BirthdaysTool(_ContactTool):
    name = "birthdays"
    description = "Upcoming birthdays from the address book."
    risk = RiskLevel.SAFE
    examples = ("whose birthday is coming up?",)

    class Args(ToolArgs):
        within_days: int = Field(default=60, ge=1, le=366)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from datetime import date, datetime

        today = date.today()
        upcoming = []
        for contact in await self.store.all():
            raw = contact.get("birthday")
            if not raw:
                continue
            try:
                birthday = datetime.fromisoformat(str(raw)).date()
            except ValueError:
                continue
            # Next occurrence, ignoring the birth year.
            next_date = birthday.replace(year=today.year)
            if next_date < today:
                next_date = birthday.replace(year=today.year + 1)
            days = (next_date - today).days
            if days <= args.within_days:
                upcoming.append(
                    {
                        "name": contact.get("name"),
                        "date": next_date.isoformat(),
                        "in_days": days,
                        "turning": next_date.year - birthday.year,
                    }
                )

        upcoming.sort(key=lambda entry: entry["in_days"])
        return {
            "count": len(upcoming),
            "birthdays": upcoming,
            "summary": "\n".join(
                f"{b['name']}: {b['date']} (in {b['in_days']} days, turning {b['turning']})"
                for b in upcoming
            )
            or f"No birthdays in the next {args.within_days} days.",
        }


class ContactsSkill(Skill):
    """A local, private address book."""

    def __init__(self) -> None:
        super().__init__()
        self._store: JsonStore | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="contacts",
            description="A local address book: add, search, update and export "
            "contacts as vCard.",
            version="1.0.0",
            permissions=frozenset({Permission.CONTACTS, Permission.FILESYSTEM_WRITE}),
            examples=(
                "what's Ana's phone number?",
                "save this email address for later",
                "whose birthday is coming up?",
            ),
            tags=("personal", "contacts"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._store = JsonStore(
            resolve_store_path(ctx, self.settings, "contacts.json"), prefix="person"
        )

    def build_tools(self) -> Sequence[Tool]:
        assert self._store is not None  # noqa: S101
        return [
            AddContactTool(self._store),
            ListContactsTool(self._store),
            FindContactTool(self._store),
            UpdateContactTool(self._store),
            DeleteContactTool(self._store),
            ExportContactsTool(self._store),
            BirthdaysTool(self._store),
        ]

    async def health(self) -> tuple[bool, str]:
        if self._store is None:
            return False, "not initialised"
        return True, f"address book: {self._store.path} (needs the 'contacts' permission)"


SKILL = ContactsSkill()

__all__ = ["SKILL", "ContactsSkill"]
