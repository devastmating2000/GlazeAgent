"""Network diagnostics: is it up, where does it resolve, what is listening.

The order these get used in is roughly the order of a real debugging session —
resolve the name, check the port, ping the host, look at what is listening
locally — so each tool reports enough to decide the next step rather than just
succeeding or failing.

Uses ``socket`` and the platform's ``ping``; no extra dependencies.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import ssl
import time
import urllib.parse
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import gather_limited, to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

COMMON_PORTS = {
    20: "ftp-data", 21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "dns",
    80: "http", 110: "pop3", 143: "imap", 443: "https", 445: "smb", 587: "smtp",
    993: "imaps", 995: "pop3s", 1433: "mssql", 3000: "dev server", 3306: "mysql",
    3389: "rdp", 5000: "dev server", 5432: "postgres", 5672: "amqp", 6379: "redis",
    8000: "http-alt", 8080: "http-alt", 8443: "https-alt", 9200: "elasticsearch",
    11434: "ollama", 27017: "mongodb",
}


class PingTool(Tool):
    name = "ping"
    description = "Check whether a host responds, and how long the round trip takes."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("network",)
    examples = ("is github.com reachable?", "is my router up?")

    class Args(ToolArgs):
        host: str
        count: int = Field(default=4, ge=1, le=20)
        timeout: float = Field(default=5.0, gt=0, le=30)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        host = args.host.strip()
        if not host:
            raise ToolExecutionError("a host is required")

        system = platform_name()
        if system == "windows":
            command = ["ping", "-n", str(args.count), "-w", str(int(args.timeout * 1000)), host]
        else:
            command = ["ping", "-c", str(args.count), "-W", str(int(args.timeout)), host]

        result = await run(command, timeout=args.timeout * args.count + 10)
        text = result.stdout

        import re

        times = [float(m) for m in re.findall(r"time[=<]([\d.]+)\s*ms", text)]
        loss_match = re.search(r"([\d.]+)%\s*(?:packet\s*)?loss", text)
        loss = float(loss_match.group(1)) if loss_match else (0.0 if times else 100.0)

        return {
            "host": host,
            "reachable": bool(times),
            "packets_sent": args.count,
            "packets_received": len(times),
            "packet_loss_percent": loss,
            "min_ms": round(min(times), 2) if times else None,
            "avg_ms": round(sum(times) / len(times), 2) if times else None,
            "max_ms": round(max(times), 2) if times else None,
            "summary": (
                f"{host} is up — {len(times)}/{args.count} replies, "
                f"average {sum(times) / len(times):.1f}ms"
                if times
                else f"{host} did not respond ({loss:.0f}% loss). "
                "The host may be down, or blocking ICMP — try network.check_port instead."
            ),
        }


class DnsLookupTool(Tool):
    name = "dns"
    description = "Resolve a hostname to its IP addresses, or an IP back to a hostname."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("network",)
    examples = ("what IP does this domain resolve to?",)

    class Args(ToolArgs):
        host: str = Field(description="Hostname or IP address.")
        reverse: bool = Field(default=False, description="Look up the name for an IP.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        host = args.host.strip()

        def _resolve() -> dict[str, Any]:
            if args.reverse:
                try:
                    name, aliases, addresses = socket.gethostbyaddr(host)
                except (socket.herror, socket.gaierror) as exc:
                    raise ToolExecutionError(f"no reverse DNS record for {host}: {exc}") from exc
                return {"hostname": name, "aliases": aliases, "addresses": addresses}
            try:
                infos = socket.getaddrinfo(host, None)
            except socket.gaierror as exc:
                raise ToolExecutionError(
                    f"could not resolve {host!r}: {exc.strerror or exc}. "
                    "Check the spelling, or whether you are online."
                ) from exc
            ipv4 = sorted({i[4][0] for i in infos if i[0] == socket.AF_INET})
            ipv6 = sorted({i[4][0] for i in infos if i[0] == socket.AF_INET6})
            return {"hostname": host, "ipv4": ipv4, "ipv6": ipv6}

        result = await to_thread(_resolve)
        if args.reverse:
            result["summary"] = f"{host} → {result['hostname']}"
        else:
            addresses = result.get("ipv4", []) + result.get("ipv6", [])
            result["summary"] = f"{host} → {', '.join(addresses) or 'no addresses'}"
        return result


class CheckPortTool(Tool):
    name = "check_port"
    description = (
        "Test whether a TCP port on a host accepts connections. More reliable "
        "than ping for 'is the service up?', since many hosts drop ICMP."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("network",)
    examples = ("is postgres listening on port 5432?", "is the API up?")

    class Args(ToolArgs):
        host: str
        port: int = Field(ge=1, le=65535)
        timeout: float = Field(default=5.0, gt=0, le=30)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(args.host, args.port), timeout=args.timeout
            )
            writer.close()
            await writer.wait_closed()
            open_port, reason = True, ""
        except TimeoutError:
            open_port, reason = False, "timed out (filtered by a firewall, or the host is down)"
        except ConnectionRefusedError:
            open_port, reason = False, "connection refused (host is up, nothing listening)"
        except socket.gaierror:
            raise ToolExecutionError(f"could not resolve {args.host!r}") from None
        except OSError as exc:
            open_port, reason = False, str(exc)

        elapsed = (time.perf_counter() - started) * 1000
        service = COMMON_PORTS.get(args.port, "")
        return {
            "host": args.host,
            "port": args.port,
            "open": open_port,
            "service": service,
            "latency_ms": round(elapsed, 1),
            "reason": reason,
            "summary": (
                f"{args.host}:{args.port}"
                + (f" ({service})" if service else "")
                + (f" is open — connected in {elapsed:.0f}ms" if open_port else f" is closed — {reason}")
            ),
        }


class ScanPortsTool(Tool):
    name = "scan_ports"
    description = (
        "Check a set of common ports on one host, concurrently. Intended for "
        "checking your own machines and services."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.MEDIUM
    tags = ("network",)
    examples = ("what services are running on my server?",)

    class Args(ToolArgs):
        host: str = "localhost"
        ports: list[int] = Field(
            default_factory=list, description="Empty checks a list of common ports."
        )
        timeout: float = Field(default=1.5, gt=0, le=10)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        ports = args.ports or sorted(COMMON_PORTS)
        if len(ports) > 200:
            raise ToolExecutionError("scanning more than 200 ports at once is not supported")

        async def _probe(port: int) -> tuple[int, bool]:
            try:
                _reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(args.host, port), timeout=args.timeout
                )
                writer.close()
                await writer.wait_closed()
                return (port, True)
            except (TimeoutError, OSError):
                return (port, False)

        results = await gather_limited([_probe(p) for p in ports], limit=32)
        open_ports = [
            {"port": outcome[0], "service": COMMON_PORTS.get(outcome[0], "unknown")}
            for outcome in results
            if isinstance(outcome, tuple) and outcome[1]
        ]
        return {
            "host": args.host,
            "scanned": len(ports),
            "open_ports": open_ports,
            "summary": f"{len(open_ports)} of {len(ports)} port(s) open on {args.host}\n"
            + "\n".join(f"  {p['port']:>6}  {p['service']}" for p in open_ports)
            or f"No open ports found on {args.host}.",
        }


class PublicIpTool(Tool):
    name = "public_ip"
    description = "The public IP address this machine appears as from the internet."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.LOW
    tags = ("network",)
    examples = ("what's my IP?",)

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        if ctx.http is None:
            raise ToolExecutionError("no HTTP client available")
        for url in ("https://api.ipify.org?format=json", "https://ifconfig.me/all.json"):
            try:
                response = await ctx.http.get(url, timeout=10)
                if response.ok:
                    data = response.json()
                    address = data.get("ip") or data.get("ip_addr")
                    if address:
                        return {"ip": address, "source": url, "summary": f"Public IP: {address}"}
            except Exception:  # noqa: BLE001 - try the next service
                continue
        raise ToolExecutionError("could not determine the public IP (no service responded)")


class LocalNetworkTool(Tool):
    name = "local"
    description = (
        "This machine's hostname, local IP addresses, default gateway and DNS "
        "servers."
    )
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("network", "system")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            hostname = socket.gethostname()
            addresses: list[str] = []
            # Connecting a UDP socket picks the address the OS would actually
            # use for outbound traffic, without sending a packet.
            try:
                probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                probe.settimeout(1)
                probe.connect(("8.8.8.8", 80))
                addresses.append(probe.getsockname()[0])
                probe.close()
            except OSError:
                pass
            try:
                for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
                    address = info[4][0]
                    if address not in addresses:
                        addresses.append(address)
            except socket.gaierror:
                pass

            nameservers = []
            from pathlib import Path

            resolv = Path("/etc/resolv.conf")
            if resolv.is_file():
                for line in resolv.read_text(errors="ignore").splitlines():
                    if line.startswith("nameserver"):
                        nameservers.append(line.split()[1])
            return {"hostname": hostname, "addresses": addresses, "nameservers": nameservers}

        result = await to_thread(_collect)

        # The gateway is a bonus: `ip` is absent on plenty of systems, and its
        # absence must not fail a call that already found the useful information.
        gateway = ""
        if platform_name() == "linux":
            with contextlib.suppress(ToolExecutionError):
                route = await run(["ip", "route", "show", "default"], timeout=10)
                parts = route.stdout.split()
                if route.ok and "via" in parts:
                    gateway = parts[parts.index("via") + 1]
        result["gateway"] = gateway
        result["summary"] = (
            f"Host: {result['hostname']}\n"
            f"Local IP: {', '.join(result['addresses']) or 'unknown'}\n"
            f"Gateway: {gateway or 'unknown'}\n"
            f"DNS: {', '.join(result['nameservers']) or 'unknown'}"
        )
        return result


class HttpHeadersTool(Tool):
    name = "http_headers"
    description = (
        "Fetch a URL's response status and headers without downloading the body. "
        "Use this to check redirects, caching, content type or whether a site is up."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("network",)
    examples = ("is this site up?", "where does this short link redirect to?")

    class Args(ToolArgs):
        url: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if ctx.http is None:
            raise ToolExecutionError("no HTTP client available")
        url = args.url if args.url.startswith(("http://", "https://")) else f"https://{args.url}"

        started = time.perf_counter()
        response = await ctx.http.request("GET", url, timeout=20)
        elapsed = (time.perf_counter() - started) * 1000

        interesting = {
            key: value
            for key, value in response.headers.items()
            if key
            in {
                "content-type", "content-length", "server", "location", "cache-control",
                "date", "last-modified", "etag", "strict-transport-security",
                "content-encoding", "x-powered-by",
            }
        }
        return {
            "url": url,
            "final_url": response.url,
            "status": response.status,
            "ok": response.ok,
            "redirected": response.url != url,
            "latency_ms": round(elapsed, 1),
            "headers": interesting,
            "all_headers": dict(response.headers),
            "summary": f"HTTP {response.status} in {elapsed:.0f}ms"
            + (f"\nRedirected to {response.url}" if response.url != url else "")
            + "\n"
            + "\n".join(f"  {k}: {v}" for k, v in interesting.items()),
        }


class SslCertificateTool(Tool):
    name = "ssl_certificate"
    description = (
        "Inspect a site's TLS certificate: issuer, subject and — most usefully — "
        "how many days until it expires."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("network", "security")
    examples = ("when does my certificate expire?",)

    class Args(ToolArgs):
        host: str
        port: int = Field(default=443, ge=1, le=65535)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        host = args.host.replace("https://", "").replace("http://", "").split("/")[0]

        def _fetch() -> dict[str, Any]:
            context = ssl.create_default_context()
            try:
                with (
                    socket.create_connection((host, args.port), timeout=10) as raw,
                    context.wrap_socket(raw, server_hostname=host) as secure,
                ):
                    return secure.getpeercert() or {}
            except ssl.SSLCertVerificationError as exc:
                raise ToolExecutionError(
                    f"certificate verification failed for {host}: {exc.verify_message or exc}"
                ) from exc
            except (socket.gaierror, TimeoutError, OSError) as exc:
                raise ToolExecutionError(f"could not connect to {host}:{args.port}: {exc}") from exc

        certificate = await to_thread(_fetch)
        from datetime import datetime

        not_after = certificate.get("notAfter", "")
        days_left = None
        if not_after:
            try:
                expiry = datetime.strptime(not_after, "%b %d %H:%M:%S %Y %Z")
                days_left = (expiry - datetime.utcnow()).days
            except ValueError:
                pass

        subject = {k: v for entry in certificate.get("subject", ()) for k, v in entry}
        issuer = {k: v for entry in certificate.get("issuer", ()) for k, v in entry}
        names = [value for kind, value in certificate.get("subjectAltName", ()) if kind == "DNS"]

        return {
            "host": host,
            "subject": subject.get("commonName"),
            "issuer": issuer.get("organizationName") or issuer.get("commonName"),
            "valid_from": certificate.get("notBefore"),
            "valid_until": not_after,
            "days_remaining": days_left,
            "alt_names": names[:20],
            "summary": f"{host}: issued by {issuer.get('organizationName', '?')}, "
            f"valid until {not_after}"
            + (
                f" ({days_left} days left)"
                + (" ⚠ expiring soon" if days_left is not None and days_left < 30 else "")
                if days_left is not None
                else ""
            ),
        }


class UrlParseTool(Tool):
    name = "parse_url"
    description = "Break a URL into its parts, including decoded query parameters."
    risk = RiskLevel.SAFE
    tags = ("network", "utility")

    class Args(ToolArgs):
        url: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(args.url)
        query = {k: v[0] if len(v) == 1 else v for k, v in urllib.parse.parse_qs(parsed.query).items()}
        return {
            "scheme": parsed.scheme,
            "host": parsed.hostname,
            "port": parsed.port,
            "path": parsed.path,
            "query": query,
            "fragment": parsed.fragment,
            "username": parsed.username,
            "summary": f"{parsed.scheme}://{parsed.hostname}"
            + (f":{parsed.port}" if parsed.port else "")
            + f"{parsed.path}"
            + (f"\nQuery: {query}" if query else ""),
        }


class TracerouteTool(Tool):
    name = "traceroute"
    description = "Trace the network path to a host, hop by hop. Useful for locating where traffic stalls."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.LOW
    timeout = 120.0
    tags = ("network",)

    class Args(ToolArgs):
        host: str
        max_hops: int = Field(default=20, ge=1, le=64)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        system = platform_name()
        binary = "tracert" if system == "windows" else "traceroute"
        command = (
            [binary, "-h", str(args.max_hops), args.host]
            if system == "windows"
            else [binary, "-m", str(args.max_hops), "-w", "2", args.host]
        )
        result = await run(command, timeout=120)
        if not result.ok and not result.stdout.strip():
            raise ToolExecutionError(
                f"{binary} is unavailable or failed: {result.stderr.strip()[:200]}"
            )
        hops = [line for line in result.stdout.splitlines() if line.strip()]
        return {
            "host": args.host,
            "hops": len(hops),
            "trace": "\n".join(hops),
            "summary": "\n".join(hops[:30]),
        }


class NetworkSkill(Skill):
    """Diagnose connectivity, in the order you would by hand."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="network",
            description="Ping, DNS, port checks, public IP, HTTP headers, TLS "
            "certificates, URL parsing and traceroute.",
            version="1.0.0",
            permissions=frozenset({Permission.NETWORK, Permission.SYSTEM_INFO}),
            examples=(
                "is github.com up?",
                "what's my public IP?",
                "when does my TLS certificate expire?",
                "is anything listening on port 5432?",
            ),
            tags=("network",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            PingTool(),
            DnsLookupTool(),
            CheckPortTool(),
            ScanPortsTool(),
            PublicIpTool(),
            LocalNetworkTool(),
            HttpHeadersTool(),
            SslCertificateTool(),
            UrlParseTool(),
            TracerouteTool(),
        ]


SKILL = NetworkSkill()

__all__ = ["SKILL", "NetworkSkill"]
