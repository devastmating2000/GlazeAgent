"""Language Server Protocol: semantic ground truth about code.

Everything Glaze knew about code before this was lexical — regex, and `ast` for
Python only. A language server knows what the compiler knows: which definition a
name resolves to, every place it is used, what type an expression has, and
whether two identically-spelled symbols are the same thing.

That distinction is what makes the difference between an assistant that
*suggests* a rename and one that performs it correctly.

The client is in :mod:`.client`; :mod:`.servers` maps a file to the server that
understands it and says what to install when none is present.
"""

from __future__ import annotations

from glaze.lsp.client import (
    SEVERITIES,
    SYMBOL_KINDS,
    Location,
    LspClient,
    LspError,
    LspPool,
    Position,
    from_uri,
    to_uri,
)
from glaze.lsp.servers import (
    SERVERS,
    ServerSpec,
    describe_all,
    find_root,
    for_path,
    language_id,
    missing_hint,
)

__all__ = [
    "SERVERS",
    "SEVERITIES",
    "SYMBOL_KINDS",
    "Location",
    "LspClient",
    "LspError",
    "LspPool",
    "Position",
    "ServerSpec",
    "describe_all",
    "find_root",
    "for_path",
    "from_uri",
    "language_id",
    "missing_hint",
    "to_uri",
]
