"""Configuration: a validated, layered, environment-aware settings tree."""

from __future__ import annotations

from glaze.config.loader import (
    CONFIG_SEARCH_PATHS,
    default_config_path,
    dump_config,
    find_config_file,
    load_config,
    write_default_config,
)
from glaze.config.schema import (
    AgentConfig,
    AppConfig,
    EmbeddingsConfig,
    GeneralConfig,
    LLMConfig,
    LoggingConfig,
    MemoryConfig,
    PathsConfig,
    PlannerConfig,
    ProviderConfig,
    SafetyConfig,
    SkillsConfig,
    VisionConfig,
    VoiceConfig,
    WakeWordConfig,
)

__all__ = [
    "AgentConfig",
    "AppConfig",
    "CONFIG_SEARCH_PATHS",
    "EmbeddingsConfig",
    "GeneralConfig",
    "LLMConfig",
    "LoggingConfig",
    "MemoryConfig",
    "PathsConfig",
    "PlannerConfig",
    "ProviderConfig",
    "SafetyConfig",
    "SkillsConfig",
    "VisionConfig",
    "VoiceConfig",
    "WakeWordConfig",
    "default_config_path",
    "dump_config",
    "find_config_file",
    "load_config",
    "write_default_config",
]
