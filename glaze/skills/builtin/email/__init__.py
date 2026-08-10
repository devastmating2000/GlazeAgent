"""Email over IMAP/SMTP.

Reading is a normal tool.  *Sending* is deliberately the highest-risk action in
the whole framework: it is irreversible, it goes to another human, and a model
mistake is visible to someone who did not consent to being in the loop.  So
``email.send`` is RiskLevel.HIGH, never parallel-safe, and requires the separate
``email.send`` permission on top of ``email.read``.

``email.draft`` exists so the agent can compose without any chance of sending —
it returns the text for the user to review.
"""

from __future__ import annotations

import email
import email.header
import email.utils
import imaplib
import smtplib
import ssl
from collections.abc import Sequence
from email.message import EmailMessage
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import html_to_text, truncate
from glaze.llm.base import ChatMessage
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

SETUP_HINT = (
    "Email is not configured. Add to your config under skills.settings.email:\n"
    "  imap_host, smtp_host, username, password (an app password, not your login)\n"
    "Optional: imap_port (993), smtp_port (587), from_address."
)


class MailConfig:
    """Validated connection settings."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.imap_host = settings.get("imap_host")
        self.imap_port = int(settings.get("imap_port", 993))
        self.smtp_host = settings.get("smtp_host")
        self.smtp_port = int(settings.get("smtp_port", 587))
        self.username = settings.get("username")
        self.password = settings.get("password")
        self.from_address = settings.get("from_address") or self.username
        self.mailbox = settings.get("mailbox", "INBOX")

    @property
    def can_read(self) -> bool:
        return bool(self.imap_host and self.username and self.password)

    @property
    def can_send(self) -> bool:
        return bool(self.smtp_host and self.username and self.password)

    def require_read(self) -> None:
        if not self.can_read:
            raise ToolExecutionError(SETUP_HINT)

    def require_send(self) -> None:
        if not self.can_send:
            raise ToolExecutionError(SETUP_HINT)


def _decode(value: str | None) -> str:
    if not value:
        return ""
    parts = email.header.decode_header(value)
    out = []
    for text, charset in parts:
        if isinstance(text, bytes):
            out.append(text.decode(charset or "utf-8", errors="replace"))
        else:
            out.append(text)
    return "".join(out).strip()


def _body_of(message: email.message.Message, *, limit: int = 4000) -> str:
    """Extract readable body text, preferring text/plain over text/html."""
    plain: list[str] = []
    html: list[str] = []
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_maintype() == "multipart" or part.get_filename():
                continue
            try:
                payload = part.get_payload(decode=True)
                if payload is None:
                    continue
                text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            except (LookupError, UnicodeDecodeError):
                continue
            (plain if part.get_content_type() == "text/plain" else html).append(text)
    else:
        payload = message.get_payload(decode=True)
        if payload:
            text = payload.decode(message.get_content_charset() or "utf-8", errors="replace")
            (plain if message.get_content_type() == "text/plain" else html).append(text)

    if plain:
        return truncate("\n".join(plain).strip(), limit)
    if html:
        return truncate(html_to_text("\n".join(html)), limit)
    return ""


class ListEmailsTool(Tool):
    name = "list"
    description = "List recent emails (subject, sender, date, unread flag)."
    permissions = frozenset({Permission.EMAIL_READ, Permission.NETWORK})
    risk = RiskLevel.MEDIUM
    examples = ("do I have new email?", "show me today's messages")

    class Args(ToolArgs):
        limit: int = Field(default=10, ge=1, le=50)
        unread_only: bool = False
        mailbox: str | None = None

    args_model = Args

    def __init__(self, config: MailConfig) -> None:
        super().__init__()
        self._config = config

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        self._config.require_read()

        def _fetch() -> list[dict[str, Any]]:
            with imaplib.IMAP4_SSL(self._config.imap_host, self._config.imap_port) as client:
                client.login(self._config.username, self._config.password)
                client.select(args.mailbox or self._config.mailbox, readonly=True)
                status, data = client.search(None, "UNSEEN" if args.unread_only else "ALL")
                if status != "OK":
                    raise ToolExecutionError("IMAP search failed")
                ids = data[0].split()[-args.limit :]
                messages: list[dict[str, Any]] = []
                for message_id in reversed(ids):
                    status, payload = client.fetch(
                        message_id, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)] FLAGS)"
                    )
                    if status != "OK" or not payload or not isinstance(payload[0], tuple):
                        continue
                    header = email.message_from_bytes(payload[0][1])
                    flags = payload[0][0].decode(errors="replace")
                    messages.append(
                        {
                            "id": message_id.decode(),
                            "from": _decode(header.get("From")),
                            "subject": _decode(header.get("Subject")) or "(no subject)",
                            "date": _decode(header.get("Date")),
                            "unread": "\\Seen" not in flags,
                        }
                    )
                return messages

        try:
            messages = await to_thread(_fetch)
        except imaplib.IMAP4.error as exc:
            raise ToolExecutionError(f"IMAP error: {exc}") from exc

        return {
            "count": len(messages),
            "messages": messages,
            "summary": "\n".join(
                f"{'●' if m['unread'] else '○'} {m['subject']} — {m['from']}" for m in messages
            )
            or "No messages.",
        }


class ReadEmailTool(Tool):
    name = "read"
    description = "Read the full body of one email by id (from email.list)."
    permissions = frozenset({Permission.EMAIL_READ, Permission.NETWORK})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        message_id: str
        mailbox: str | None = None
        mark_read: bool = False

    args_model = Args

    def __init__(self, config: MailConfig) -> None:
        super().__init__()
        self._config = config

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        self._config.require_read()

        def _fetch() -> dict[str, Any]:
            with imaplib.IMAP4_SSL(self._config.imap_host, self._config.imap_port) as client:
                client.login(self._config.username, self._config.password)
                client.select(args.mailbox or self._config.mailbox, readonly=not args.mark_read)
                command = "RFC822" if args.mark_read else "BODY.PEEK[]"
                status, payload = client.fetch(args.message_id.encode(), f"({command})")
                if status != "OK" or not payload or not isinstance(payload[0], tuple):
                    raise ToolExecutionError(f"could not fetch message {args.message_id}")
                message = email.message_from_bytes(payload[0][1])
                return {
                    "id": args.message_id,
                    "from": _decode(message.get("From")),
                    "to": _decode(message.get("To")),
                    "subject": _decode(message.get("Subject")) or "(no subject)",
                    "date": _decode(message.get("Date")),
                    "body": _body_of(message),
                }

        return await to_thread(_fetch)


class SummariseInboxTool(Tool):
    name = "summarise"
    description = (
        "Read recent emails and summarise what needs attention. "
        "Costs one model call on top of the fetch."
    )
    permissions = frozenset({Permission.EMAIL_READ, Permission.NETWORK})
    risk = RiskLevel.MEDIUM
    examples = ("anything important in my inbox?",)

    class Args(ToolArgs):
        limit: int = Field(default=10, ge=1, le=30)
        unread_only: bool = True

    args_model = Args

    def __init__(self, config: MailConfig, lister: ListEmailsTool) -> None:
        super().__init__()
        self._config = config
        self._lister = lister

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if ctx.llm is None:
            raise ToolExecutionError("no language model is configured")
        listing = await self._lister.execute(
            ListEmailsTool.Args(limit=args.limit, unread_only=args.unread_only), ctx
        )
        messages = listing["messages"]
        if not messages:
            return {"summary": "No messages to summarise.", "count": 0}

        digest = "\n".join(
            f"- From: {m['from']} | Subject: {m['subject']} | {m['date']}" for m in messages
        )
        completion = await ctx.llm.complete(
            [
                ChatMessage.system(
                    "Summarise this inbox for a busy person. Group by urgency. "
                    "Call out anything that needs a reply, a deadline or a payment. "
                    "Be brief and concrete."
                ),
                ChatMessage.user(digest),
            ],
            role="summarizer",
            temperature=0.3,
        )
        return {"count": len(messages), "summary": completion.text}


class DraftEmailTool(Tool):
    name = "draft"
    description = (
        "Compose an email without sending it. Returns the draft for the user to "
        "review — always draft before sending."
    )
    permissions = frozenset({Permission.EMAIL_READ})
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        to: str
        subject: str
        intent: str = Field(description="What the message should say, in your own words.")
        tone: str = Field(default="friendly but professional")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if ctx.llm is None:
            raise ToolExecutionError("no language model is configured")
        completion = await ctx.llm.complete(
            [
                ChatMessage.system(
                    f"Write an email body in a {args.tone} tone. Return only the body — "
                    "no subject line, no commentary, no placeholders like [Your Name] "
                    "unless the user's name is genuinely unknown."
                ),
                ChatMessage.user(f"To: {args.to}\nSubject: {args.subject}\n\nIntent: {args.intent}"),
            ],
            temperature=0.5,
        )
        return {
            "to": args.to,
            "subject": args.subject,
            "body": completion.text,
            "sent": False,
            "summary": f"Draft to {args.to}\nSubject: {args.subject}\n\n{completion.text}",
        }


class SendEmailTool(Tool):
    name = "send"
    description = (
        "Send an email. This is irreversible and goes to a real person — show the "
        "user the full text and get explicit agreement before calling this."
    )
    permissions = frozenset({Permission.EMAIL_SEND, Permission.NETWORK})
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(ToolArgs):
        to: str = Field(description="Recipient address (comma-separated for several).")
        subject: str
        body: str
        cc: str = ""
        bcc: str = ""

    args_model = Args

    def __init__(self, config: MailConfig) -> None:
        super().__init__()
        self._config = config

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        self._config.require_send()

        def _send() -> None:
            message = EmailMessage()
            message["From"] = self._config.from_address
            message["To"] = args.to
            message["Subject"] = args.subject
            if args.cc:
                message["Cc"] = args.cc
            message["Date"] = email.utils.formatdate(localtime=True)
            message["Message-ID"] = email.utils.make_msgid()
            message.set_content(args.body)

            recipients = [
                a.strip()
                for a in f"{args.to},{args.cc},{args.bcc}".split(",")
                if a.strip()
            ]
            context = ssl.create_default_context()
            if self._config.smtp_port == 465:
                with smtplib.SMTP_SSL(
                    self._config.smtp_host, self._config.smtp_port, context=context
                ) as server:
                    server.login(self._config.username, self._config.password)
                    server.send_message(message, to_addrs=recipients)
            else:
                with smtplib.SMTP(self._config.smtp_host, self._config.smtp_port) as server:
                    server.starttls(context=context)
                    server.login(self._config.username, self._config.password)
                    server.send_message(message, to_addrs=recipients)

        try:
            await to_thread(_send)
        except smtplib.SMTPAuthenticationError as exc:
            raise ToolExecutionError(
                "SMTP authentication failed — most providers require an app-specific "
                "password rather than your account password."
            ) from exc
        except smtplib.SMTPException as exc:
            raise ToolExecutionError(f"sending failed: {exc}") from exc

        await ctx.emit("email.sent", to=args.to, subject=args.subject)
        return {
            "to": args.to,
            "subject": args.subject,
            "sent": True,
            "summary": f"Email sent to {args.to}.",
        }


class EmailSkill(Skill):
    """Read, summarise, draft and (carefully) send email."""

    def __init__(self) -> None:
        super().__init__()
        self._config: MailConfig | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="email",
            description="Read and summarise your inbox, draft replies, send messages.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.EMAIL_READ, Permission.EMAIL_SEND, Permission.NETWORK}
            ),
            examples=(
                "anything urgent in my email?",
                "draft a reply saying I'll be late",
            ),
            tags=("personal", "network"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._config = MailConfig(self.settings)
        if not self._config.can_read and not self._config.can_send:
            self.mark_unavailable("credentials not configured")

    def build_tools(self) -> Sequence[Tool]:
        assert self._config is not None  # noqa: S101
        lister = ListEmailsTool(self._config)
        return [
            lister,
            ReadEmailTool(self._config),
            SummariseInboxTool(self._config, lister),
            DraftEmailTool(),
            SendEmailTool(self._config),
        ]

    async def health(self) -> tuple[bool, str]:
        if self._config is None:
            return False, "not initialised"
        capabilities = []
        if self._config.can_read:
            capabilities.append("read")
        if self._config.can_send:
            capabilities.append("send")
        if not capabilities:
            return False, "not configured (see skills.settings.email)"
        return True, "+".join(capabilities)


SKILL = EmailSkill()

__all__ = ["SKILL", "EmailSkill", "MailConfig"]
