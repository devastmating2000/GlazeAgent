"""Async HTTP client with a zero-dependency fallback.

Every network-touching part of Glaze (LLM providers, weather, web search,
Spotify) goes through :class:`HttpClient` rather than importing ``httpx`` or
``requests`` directly.  Two benefits:

* the framework installs and runs with **no** HTTP dependency — the urllib
  backend runs blocking calls in a worker thread, including SSE line streaming;
* tests inject :class:`FakeHttpClient` and never touch the network.

``httpx`` is used automatically when installed (real async IO, HTTP/2, proper
connection pooling); the fallback exists so nothing is ever *blocked* on it.
"""

from __future__ import annotations

import asyncio
import json as jsonlib
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from glaze.core.errors import GlazeError

_log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 60.0
DEFAULT_USER_AGENT = "glaze-agent/0.1 (+https://github.com/devastmating2000/GlazeAgent)"


class HttpError(GlazeError):
    """Non-2xx response or transport failure."""

    code = "http_error"

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str | None = None,
        url: str | None = None,
    ) -> None:
        # 408/429/5xx are worth retrying; everything else is a client bug.
        retryable = status is None or status in (408, 409, 425, 429) or status >= 500
        super().__init__(
            message,
            details={"status": status, "url": url, "body": (body or "")[:500]},
            retryable=retryable,
        )
        self.status = status
        self.body = body or ""
        self.url = url


@dataclass(slots=True)
class HttpResponse:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    content: bytes = b""
    url: str = ""

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        try:
            return jsonlib.loads(self.text or "null")
        except ValueError as exc:
            raise HttpError(
                f"response was not valid JSON: {exc}", status=self.status, body=self.text[:500]
            ) from exc

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def raise_for_status(self) -> "HttpResponse":
        if not self.ok:
            raise HttpError(
                f"HTTP {self.status} for {self.url}",
                status=self.status,
                body=self.text,
                url=self.url,
            )
        return self


@runtime_checkable
class HttpClientProtocol(Protocol):
    """The surface the rest of Glaze depends on (easy to fake in tests)."""

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = ...,
        json: Any | None = ...,
        data: bytes | str | None = ...,
        headers: Mapping[str, str] | None = ...,
        timeout: float | None = ...,
    ) -> HttpResponse: ...

    def stream_lines(
        self,
        method: str,
        url: str,
        *,
        json: Any | None = ...,
        headers: Mapping[str, str] | None = ...,
        timeout: float | None = ...,
    ) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


class HttpClient:
    """Backend-agnostic async HTTP client."""

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        headers: Mapping[str, str] | None = None,
        prefer_httpx: bool = True,
        verify: bool = True,
    ) -> None:
        self.timeout = timeout
        self.default_headers: dict[str, str] = {"User-Agent": DEFAULT_USER_AGENT}
        self.default_headers.update(headers or {})
        self._verify = verify
        self._httpx_client: Any = None
        self._lock = asyncio.Lock()
        self._backend = "urllib"
        if prefer_httpx and _httpx_available():
            self._backend = "httpx"

    @property
    def backend(self) -> str:
        """``"httpx"`` or ``"urllib"`` — surfaced by ``glaze doctor``."""
        return self._backend

    # -- requests ---------------------------------------------------------- #
    async def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any | None = None,
        data: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        merged = {**self.default_headers, **(headers or {})}
        effective_timeout = timeout if timeout is not None else self.timeout
        if params:
            url = _append_params(url, params)

        if self._backend == "httpx":
            return await self._httpx_request(method, url, json, data, merged, effective_timeout)
        return await asyncio.to_thread(
            _urllib_request, method, url, json, data, merged, effective_timeout, self._verify
        )

    async def get(self, url: str, **kwargs: Any) -> HttpResponse:
        return await self.request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> HttpResponse:
        return await self.request("POST", url, **kwargs)

    async def get_json(self, url: str, **kwargs: Any) -> Any:
        response = await self.get(url, **kwargs)
        return response.raise_for_status().json()

    async def post_json(self, url: str, json: Any, **kwargs: Any) -> Any:
        response = await self.post(url, json=json, **kwargs)
        return response.raise_for_status().json()

    async def download(self, url: str, destination: str, **kwargs: Any) -> int:
        """Fetch ``url`` into ``destination``; returns the byte count written."""
        response = await self.get(url, **kwargs)
        response.raise_for_status()
        from pathlib import Path

        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_bytes, response.content)
        return len(response.content)

    # -- streaming --------------------------------------------------------- #
    async def stream_lines(
        self,
        method: str,
        url: str,
        *,
        json: Any | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[str]:
        """Yield response body lines as they arrive (the basis of SSE streaming)."""
        merged = {**self.default_headers, **(headers or {})}
        effective_timeout = timeout if timeout is not None else self.timeout
        if self._backend == "httpx":
            async for line in self._httpx_stream(method, url, json, merged, effective_timeout):
                yield line
            return
        async for line in self._urllib_stream(method, url, json, merged, effective_timeout):
            yield line

    async def stream_sse(
        self,
        url: str,
        *,
        json: Any | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        method: str = "POST",
    ) -> AsyncIterator[str]:
        """Yield ``data:`` payloads from a Server-Sent Events endpoint.

        Terminates on the conventional ``[DONE]`` sentinel used by OpenAI-style
        APIs.  Comment lines and ``event:``/``id:`` fields are skipped.
        """
        async for line in self.stream_lines(
            method, url, json=json, headers=headers, timeout=timeout
        ):
            stripped = line.strip()
            if not stripped or stripped.startswith(":"):
                continue
            if stripped.startswith("data:"):
                payload = stripped[5:].strip()
                if payload == "[DONE]":
                    return
                yield payload

    # -- backends ---------------------------------------------------------- #
    async def _ensure_httpx(self) -> Any:
        if self._httpx_client is None:
            async with self._lock:
                if self._httpx_client is None:
                    import httpx  # noqa: PLC0415 - optional dependency

                    self._httpx_client = httpx.AsyncClient(
                        timeout=self.timeout, follow_redirects=True, verify=self._verify
                    )
        return self._httpx_client

    async def _httpx_request(
        self,
        method: str,
        url: str,
        json: Any,
        data: bytes | str | None,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        client = await self._ensure_httpx()
        import httpx  # noqa: PLC0415

        try:
            response = await client.request(
                method, url, json=json, content=data, headers=headers, timeout=timeout
            )
        except httpx.TimeoutException as exc:
            raise HttpError(f"request to {url} timed out", url=url) from exc
        except httpx.HTTPError as exc:
            raise HttpError(f"request to {url} failed: {exc}", url=url) from exc
        return HttpResponse(
            status=response.status_code,
            headers={k.lower(): v for k, v in response.headers.items()},
            content=response.content,
            url=str(response.url),
        )

    async def _httpx_stream(
        self,
        method: str,
        url: str,
        json: Any,
        headers: dict[str, str],
        timeout: float,
    ) -> AsyncIterator[str]:
        client = await self._ensure_httpx()
        import httpx  # noqa: PLC0415

        try:
            async with client.stream(
                method, url, json=json, headers=headers, timeout=timeout
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise HttpError(
                        f"HTTP {response.status_code} for {url}",
                        status=response.status_code,
                        body=body,
                        url=url,
                    )
                async for line in response.aiter_lines():
                    yield line
        except httpx.HTTPError as exc:
            raise HttpError(f"streaming request to {url} failed: {exc}", url=url) from exc

    async def _urllib_stream(
        self,
        method: str,
        url: str,
        json: Any,
        headers: dict[str, str],
        timeout: float,
    ) -> AsyncIterator[str]:
        """Blocking urllib read pumped into an asyncio queue by a worker thread."""
        queue: asyncio.Queue[str | None | BaseException] = asyncio.Queue(maxsize=256)
        loop = asyncio.get_running_loop()

        def _pump() -> None:
            try:
                request = _build_request(method, url, json, None, headers)
                with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                    for raw in response:
                        loop.call_soon_threadsafe(
                            queue.put_nowait, raw.decode("utf-8", errors="replace").rstrip("\n")
                        )
            except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
                body = exc.read().decode("utf-8", errors="replace")
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    HttpError(f"HTTP {exc.code} for {url}", status=exc.code, body=body, url=url),
                )
            except Exception as exc:  # noqa: BLE001 # pragma: no cover
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=_pump, name="glaze-http-stream", daemon=True)
        thread.start()
        while True:
            item = await queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def aclose(self) -> None:
        if self._httpx_client is not None:
            await self._httpx_client.aclose()
            self._httpx_client = None

    async def __aenter__(self) -> "HttpClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


# --------------------------------------------------------------------------- #
# urllib backend helpers
# --------------------------------------------------------------------------- #
def _build_request(
    method: str,
    url: str,
    json: Any,
    data: bytes | str | None,
    headers: Mapping[str, str],
) -> urllib.request.Request:
    body: bytes | None = None
    final_headers = dict(headers)
    if json is not None:
        body = jsonlib.dumps(json).encode("utf-8")
        final_headers.setdefault("Content-Type", "application/json")
    elif data is not None:
        body = data.encode("utf-8") if isinstance(data, str) else data
    return urllib.request.Request(url, data=body, headers=final_headers, method=method.upper())


def _urllib_request(
    method: str,
    url: str,
    json: Any,
    data: bytes | str | None,
    headers: Mapping[str, str],
    timeout: float,
    verify: bool,
) -> HttpResponse:
    request = _build_request(method, url, json, data, headers)
    context = None
    if not verify:  # pragma: no cover - opt-in escape hatch for local self-signed servers
        import ssl

        context = ssl._create_unverified_context()  # noqa: S323
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:  # noqa: S310
            return HttpResponse(
                status=response.status,
                headers={k.lower(): v for k, v in response.headers.items()},
                content=response.read(),
                url=response.url,
            )
    except urllib.error.HTTPError as exc:
        return HttpResponse(
            status=exc.code,
            headers={k.lower(): v for k, v in (exc.headers or {}).items()},
            content=exc.read(),
            url=url,
        )
    except urllib.error.URLError as exc:
        raise HttpError(f"request to {url} failed: {exc.reason}", url=url) from exc
    except TimeoutError as exc:
        raise HttpError(f"request to {url} timed out", url=url) from exc


def _append_params(url: str, params: Mapping[str, Any]) -> str:
    clean = {k: v for k, v in params.items() if v is not None}
    if not clean:
        return url
    separator = "&" if "?" in url else "?"
    return url + separator + urllib.parse.urlencode(clean, doseq=True)


def _httpx_available() -> bool:
    try:
        import httpx  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


# --------------------------------------------------------------------------- #
# Test double
# --------------------------------------------------------------------------- #
class FakeHttpClient:
    """Scripted HTTP client for tests.

    Routes are matched by ``"METHOD url-substring"``; the value is either an
    :class:`HttpResponse`, a JSON-able object, or a callable taking the request
    kwargs.  ``calls`` records every request for assertions.
    """

    def __init__(self, routes: dict[str, Any] | None = None) -> None:
        self.routes: dict[str, Any] = routes or {}
        self.calls: list[dict[str, Any]] = []
        self.stream_payloads: list[str] = []
        self.backend = "fake"

    def route(self, key: str, value: Any) -> "FakeHttpClient":
        self.routes[key] = value
        return self

    async def request(self, method: str, url: str, **kwargs: Any) -> HttpResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        for key, value in self.routes.items():
            parts = key.split(" ", 1)
            route_method, fragment = (parts[0], parts[1]) if len(parts) == 2 else ("*", parts[0])
            if route_method not in ("*", method.upper()):
                continue
            if fragment in url:
                if callable(value):
                    value = value(method=method, url=url, **kwargs)
                if isinstance(value, HttpResponse):
                    return value
                return HttpResponse(
                    status=200,
                    content=jsonlib.dumps(value).encode(),
                    url=url,
                    headers={"content-type": "application/json"},
                )
        return HttpResponse(status=404, content=b'{"error":"no fake route"}', url=url)

    async def get(self, url: str, **kwargs: Any) -> HttpResponse:
        return await self.request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> HttpResponse:
        return await self.request("POST", url, **kwargs)

    async def get_json(self, url: str, **kwargs: Any) -> Any:
        return (await self.get(url, **kwargs)).raise_for_status().json()

    async def post_json(self, url: str, json: Any, **kwargs: Any) -> Any:
        return (await self.post(url, json=json, **kwargs)).raise_for_status().json()

    async def stream_lines(self, method: str, url: str, **kwargs: Any) -> AsyncIterator[str]:
        self.calls.append({"method": method, "url": url, "stream": True, **kwargs})
        for payload in self.stream_payloads:
            yield payload

    async def stream_sse(self, url: str, **kwargs: Any) -> AsyncIterator[str]:
        async for line in self.stream_lines(kwargs.pop("method", "POST"), url, **kwargs):
            stripped = line.strip()
            if stripped.startswith("data:"):
                data = stripped[5:].strip()
                if data == "[DONE]":
                    return
                yield data
            elif stripped:
                yield stripped

    async def aclose(self) -> None:
        return None


__all__ = [
    "DEFAULT_TIMEOUT",
    "FakeHttpClient",
    "HttpClient",
    "HttpClientProtocol",
    "HttpError",
    "HttpResponse",
]
