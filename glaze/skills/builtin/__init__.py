"""Skills that ship with Glaze.

Every sub-package here is discovered automatically by
:class:`~glaze.skills.loader.SkillLoader` and exposes a module-level ``SKILL``.
They are ordinary skills with no privileged access — a third-party skill in
``~/.local/share/glaze/skills/`` has exactly the same capabilities.

Grouping:

* **core** — ``datetime``, ``memory``
* **files & shell** — ``filesystem``, ``shell``
* **machine** — ``system``, ``clipboard``, ``notifications``
* **desktop** — ``desktop``, ``vision``, ``apps``
* **network** — ``browser``, ``weather``
* **personal** — ``calendar``, ``email``, ``media``, ``spotify``
"""
