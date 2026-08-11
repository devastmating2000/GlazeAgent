"""Configuration schema and the layered loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from glaze.config.loader import (
    deep_merge,
    env_overrides,
    expand_env_vars,
    find_config_file,
    load_config,
    write_default_config,
)
from glaze.config.schema import AppConfig, LLMConfig, ProviderConfig, SafetyConfig
from glaze.core.errors import ConfigError
from glaze.core.types import Permission


class TestDefaults:
    def test_packaged_defaults_load(self) -> None:
        config = load_config(ensure_dirs=False, use_env=False)
        assert config.general.assistant_name == "Glaze"
        assert config.wakeword.keyword == "glaze"
        assert "scripted" in config.llm.providers

    def test_derived_paths(self, tmp_path: Path) -> None:
        config = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path)}})
        assert config.logging.directory == tmp_path / "logs"
        assert config.memory.database == tmp_path / "memory.db"
        assert config.paths.cache_dir == tmp_path / "cache"

    def test_default_sandbox_covers_home_and_the_launch_directory(self) -> None:
        """Running Glaze inside a project outside $HOME must still work."""
        config = AppConfig()
        assert Path.home() in config.safety.allowed_paths
        cwd = Path.cwd().resolve()
        try:
            cwd.relative_to(Path.home())
        except ValueError:
            assert cwd in config.safety.allowed_paths


class TestValidation:
    def test_unknown_key_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "glaze.yaml"
        path.write_text("general:\n  assistant_naem: Typo\n")
        with pytest.raises(ConfigError, match="assistant_naem"):
            load_config(path, ensure_dirs=False, use_env=False)

    def test_default_provider_must_exist(self) -> None:
        with pytest.raises(ValueError, match=r"llm\.default"):
            LLMConfig(default="absent", providers={"real": ProviderConfig()})

    def test_role_must_reference_known_provider(self) -> None:
        with pytest.raises(ValueError, match=r"llm\.roles\.planner"):
            LLMConfig(
                default="real", roles={"planner": "ghost"}, providers={"real": ProviderConfig()}
            )

    def test_invalid_risk_level_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            SafetyConfig(confirm_at="catastrophic")

    def test_invalid_permission_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            SafetyConfig(permissions=["telepathy"])

    def test_wildcard_permission_grants_everything(self) -> None:
        assert SafetyConfig(permissions=["*"]).granted_permissions() == set(Permission)

    def test_debug_flag_implies_debug_level(self) -> None:
        config = AppConfig.model_validate({"logging": {"debug": True}})
        assert config.logging.level == "DEBUG"
        assert config.logging.verbose is True


class TestLayering:
    def test_deep_merge_merges_dicts_and_replaces_lists(self) -> None:
        base = {"a": {"x": 1, "y": 2}, "list": [1, 2, 3]}
        overlay = {"a": {"y": 99}, "list": [9]}
        assert deep_merge(base, overlay) == {"a": {"x": 1, "y": 99}, "list": [9]}

    def test_file_overrides_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "glaze.yaml"
        path.write_text("general:\n  assistant_name: Bolt\nagent:\n  max_iterations: 3\n")
        config = load_config(path, ensure_dirs=False, use_env=False)
        assert config.general.assistant_name == "Bolt"
        assert config.agent.max_iterations == 3
        # Untouched sections keep their defaults.
        assert config.wakeword.keyword == "glaze"

    def test_env_overrides_are_nested_and_typed(self) -> None:
        env = {
            "GLAZE_GENERAL__ASSISTANT_NAME": "Env",
            "GLAZE_AGENT__MAX_ITERATIONS": "9",
            "GLAZE_AGENT__PARALLEL_TOOLS": "false",
            "GLAZE_CONFIG": "/should/be/ignored",
            "UNRELATED": "x",
        }
        result = env_overrides(environ=env)
        assert result == {
            "general": {"assistant_name": "Env"},
            "agent": {"max_iterations": 9, "parallel_tools": False},
        }

    def test_launcher_variables_are_not_configuration(self) -> None:
        """``GLAZE_PYTHON`` tells the desktop shell which interpreter to spawn.

        The agent it spawns inherits the variable, so treating it as a config
        key would make the documented escape hatch fail every start that used
        it — with "python: Extra inputs are not permitted", which names nothing
        the user typed.
        """
        env = {
            "GLAZE_PYTHON": "/opt/py/bin/python",
            "GLAZE_CWD": "/home/me/code",
            "GLAZE_NO_VENV": "1",
            "GLAZE_NO_PAUSE": "1",
            "GLAZE_GENERAL__ASSISTANT_NAME": "Env",
        }
        assert env_overrides(environ=env) == {"general": {"assistant_name": "Env"}}

    def test_a_config_loads_with_the_launcher_variables_set(self, monkeypatch) -> None:
        monkeypatch.setenv("GLAZE_PYTHON", "/opt/py/bin/python")
        monkeypatch.setenv("GLAZE_CWD", "/home/me/code")
        # Would raise ConfigError("python: Extra inputs are not permitted").
        config = load_config(use_env=True, ensure_dirs=False, register_secrets=False)
        assert config.general.assistant_name

    def test_explicit_overrides_win(self, tmp_path: Path) -> None:
        path = tmp_path / "glaze.yaml"
        path.write_text("general:\n  assistant_name: FromFile\n")
        config = load_config(
            path,
            ensure_dirs=False,
            use_env=False,
            overrides={"general": {"assistant_name": "FromCode"}},
        )
        assert config.general.assistant_name == "FromCode"

    def test_missing_explicit_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "absent.yaml")


class TestEnvExpansion:
    def test_expands_set_variables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_KEY", "secret-value")
        assert expand_env_vars({"api_key": "${MY_KEY}"}) == {"api_key": "secret-value"}

    def test_uses_default_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NOT_SET", raising=False)
        assert expand_env_vars("${NOT_SET:-fallback}") == "fallback"

    def test_unset_without_default_becomes_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A whole-value placeholder must not leak the literal ``${VAR}``."""
        monkeypatch.delenv("NOT_SET", raising=False)
        assert expand_env_vars("${NOT_SET}") is None

    def test_recurses_into_structures(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOST", "example.com")
        data = {"providers": [{"base_url": "https://${HOST}/v1"}]}
        assert expand_env_vars(data) == {"providers": [{"base_url": "https://example.com/v1"}]}


class TestHelpers:
    def test_write_default_config_creates_file(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "glaze.yaml"
        written = write_default_config(target)
        assert written.exists()
        assert "wakeword" in written.read_text()

    def test_write_default_config_refuses_overwrite(self, tmp_path: Path) -> None:
        target = tmp_path / "glaze.yaml"
        write_default_config(target)
        with pytest.raises(ConfigError, match="already exists"):
            write_default_config(target)
        write_default_config(target, force=True)  # succeeds

    def test_secrets_are_collected_for_redaction(self) -> None:
        config = AppConfig(
            llm=LLMConfig(
                default="p",
                providers={"p": ProviderConfig(api_key="sk-verysecretvalue123456")},
            )
        )
        assert "sk-verysecretvalue123456" in config.secrets()

    def test_summary_has_no_secrets(self) -> None:
        config = AppConfig(
            llm=LLMConfig(
                default="p", providers={"p": ProviderConfig(api_key="sk-topsecret1234567")}
            )
        )
        assert "sk-topsecret1234567" not in str(config.summary())

    def test_find_config_file_prefers_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "custom.yaml"
        path.write_text("version: 1\n")
        monkeypatch.setenv("GLAZE_CONFIG", str(path))
        assert find_config_file() == path

    def test_for_role_falls_back_to_default(self) -> None:
        config = LLMConfig(
            default="a", roles={"planner": "b"}, providers={"a": ProviderConfig(), "b": ProviderConfig()}
        )
        assert config.for_role("planner") == "b"
        assert config.for_role("summarizer") == "a"
