"""Embedding backends.

The default is :class:`HashingEmbedder`: a deterministic, offline, zero-
dependency embedder built on hashed character n-grams and word unigrams.  It is
not competitive with a trained model on paraphrase, but for recall over a few
thousand personal memories — where the query usually shares vocabulary with the
memory ("what's my preferred browser?") — it works well, costs nothing, and
means memory search functions on a plane.

Swap in :class:`APIEmbedder` (OpenAI / Ollama / LM Studio) via
``memory.embeddings.provider`` when quality matters more than independence.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from glaze.config.schema import EmbeddingsConfig
from glaze.core.errors import ConfigError
from glaze.observability.logging import get_logger

_log = get_logger("memory.embeddings")

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Feature-hashing embedder: deterministic, offline, dependency-free.

    Each document is projected into ``dimensions`` buckets using word unigrams,
    word bigrams and character 4-grams.  Counts are sub-linearly scaled and the
    vector is L2-normalised, so cosine similarity behaves sensibly.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_one(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        features = Counter(self._features(text))
        vector = [0.0] * self.dimensions
        for feature, count in features.items():
            index = self._bucket(feature)
            # Signed hashing keeps collisions from systematically inflating
            # similarity between unrelated documents.
            sign = 1.0 if (self._bucket(feature + "#sign") & 1) == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    def _features(self, text: str) -> list[str]:
        lowered = text.lower()
        words = _TOKEN.findall(lowered)
        features: list[str] = list(words)
        features.extend(f"{a}_{b}" for a, b in itertools.pairwise(words))
        compact = "".join(words)
        features.extend(compact[i : i + 4] for i in range(max(0, len(compact) - 3)))
        return features

    def _bucket(self, feature: str) -> int:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dimensions

    def __repr__(self) -> str:  # pragma: no cover
        return f"<HashingEmbedder dims={self.dimensions}>"


class APIEmbedder:
    """Embeds through an HTTP embedding endpoint (OpenAI-compatible or Ollama).

    Falls back to :class:`HashingEmbedder` when the endpoint is unreachable —
    degraded recall beats a memory system that raises mid-conversation.
    """

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        dimensions: int = 1536,
        http_client: Any = None,
        batch_size: int = 32,
    ) -> None:
        self.provider = provider
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._api_key = api_key
        self._fallback = HashingEmbedder(dimensions=dimensions)
        self._degraded = False
        defaults = {
            "openai": "https://api.openai.com/v1",
            "lmstudio": "http://localhost:1234/v1",
            "ollama": "http://localhost:11434",
        }
        self.base_url = (base_url or defaults.get(provider) or "").rstrip("/")
        if not self.base_url:
            raise ConfigError(f"embeddings provider {provider!r} needs a base_url")
        if http_client is None:
            from glaze.core.http import HttpClient

            http_client = HttpClient(timeout=30)
            self._owns_http = True
        else:
            self._owns_http = False
        self._http = http_client

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._degraded:
            return await self._fallback.embed(texts)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            try:
                vectors.extend(await self._embed_batch(batch))
            except Exception as exc:  # noqa: BLE001 - degrade, never fail a turn
                _log.warning(
                    "embedding backend failed; falling back to hashing embedder",
                    extra={"provider": self.provider, "error": str(exc)},
                )
                self._degraded = True
                return await self._fallback.embed(texts)
        return vectors

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        if self.provider == "ollama":
            response = await self._http.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
                headers=headers,
            )
            response.raise_for_status()
            return response.json().get("embeddings", [])

        response = await self._http.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": batch},
            headers=headers,
        )
        response.raise_for_status()
        data = response.json().get("data", [])
        return [item["embedding"] for item in data]

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    def __repr__(self) -> str:  # pragma: no cover
        return f"<APIEmbedder {self.provider}:{self.model} dims={self.dimensions}>"


def create_embedder(config: EmbeddingsConfig, *, http_client: Any = None) -> Any:
    """Build the embedder described by configuration."""
    if config.provider == "hashing":
        return HashingEmbedder(dimensions=config.dimensions)
    return APIEmbedder(
        provider=config.provider,
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        dimensions=config.dimensions,
        http_client=http_client,
        batch_size=config.batch_size,
    )


__all__ = ["APIEmbedder", "HashingEmbedder", "create_embedder"]
