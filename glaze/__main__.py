"""Allow ``python -m glaze`` as well as the ``glaze`` console script."""

from __future__ import annotations

import sys

from glaze.cli.app import main

if __name__ == "__main__":
    sys.exit(main())
