"""The skill plugin system.

Skills bundle related tools with the metadata needed to enable, permission and
document them.  See :mod:`glaze.skills.base` for the contract and
:mod:`glaze.skills.loader` for discovery and hot reload.
"""

from __future__ import annotations

from glaze.skills.base import SimpleSkill, Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.skills.loader import LoadedSkill, SkillLoader, SkillLoadFailure

__all__ = [
    "LoadedSkill",
    "SimpleSkill",
    "Skill",
    "SkillContext",
    "SkillLoadFailure",
    "SkillLoader",
    "SkillManifest",
]
