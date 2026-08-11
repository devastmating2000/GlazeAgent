"""The skills added beyond the original sixteen.

Grouped by skill. Everything runs offline: git operates on a repository created
in a temp directory, HTTP goes through FakeHttpClient, and anything needing an
absent optional dependency is skipped rather than faked.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.core.http import FakeHttpClient
from glaze.core.optional import have
from glaze.core.process import run
from glaze.core.types import Permission
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext


# --------------------------------------------------------------------------- #
# text
# --------------------------------------------------------------------------- #
class TestTextSkill:
    @pytest.mark.parametrize(
        ("operation", "text", "expected"),
        [
            ("snake", "helloWorldAgain", "hello_world_again"),
            ("kebab", "Hello World", "hello-world"),
            ("camel", "hello world again", "helloWorldAgain"),
            ("pascal", "hello world", "HelloWorld"),
            ("upper", "abc", "ABC"),
            ("reverse", "abc", "cba"),
        ],
    )
    async def test_transform(self, operation: str, text: str, expected: str) -> None:
        from glaze.skills.builtin.text import TransformTool

        tool = TransformTool()
        result = await tool.execute(tool.Args(text=text, operation=operation), ToolContext())
        assert result["result"] == expected

    @pytest.mark.parametrize("scheme", ["base64", "base32", "hex", "url", "rot13"])
    async def test_encode_round_trips(self, scheme: str) -> None:
        from glaze.skills.builtin.text import EncodeTool

        tool = EncodeTool()
        original = "hello glaze — 123!"
        encoded = await tool.execute(tool.Args(text=original, scheme=scheme), ToolContext())
        decoded = await tool.execute(
            tool.Args(text=encoded["result"], scheme=scheme, decode=True), ToolContext()
        )
        assert decoded["result"] == original

    async def test_encode_rejects_bad_input(self) -> None:
        from glaze.skills.builtin.text import EncodeTool

        tool = EncodeTool()
        with pytest.raises(ToolExecutionError, match="could not decode"):
            await tool.execute(
                tool.Args(text="not!valid!hex", scheme="hex", decode=True), ToolContext()
            )

    async def test_extract_emails_and_urls(self) -> None:
        from glaze.skills.builtin.text import ExtractTool

        tool = ExtractTool()
        text = "Mail a@b.com or c@d.org, see https://example.com/x and http://y.dev"
        emails = await tool.execute(tool.Args(text=text, kind="emails"), ToolContext())
        urls = await tool.execute(tool.Args(text=text, kind="urls"), ToolContext())
        assert emails["items"] == ["a@b.com", "c@d.org"]
        assert len(urls["items"]) == 2

    async def test_extract_rejects_impossible_ips(self) -> None:
        from glaze.skills.builtin.text import ExtractTool

        tool = ExtractTool()
        result = await tool.execute(
            tool.Args(text="valid 10.0.0.1 invalid 999.1.1.1", kind="ips"), ToolContext()
        )
        assert result["items"] == ["10.0.0.1"]

    async def test_regex_find_and_replace(self) -> None:
        from glaze.skills.builtin.text import RegexTool

        tool = RegexTool()
        found = await tool.execute(
            tool.Args(text="a1 b2 c3", pattern=r"([a-z])(\d)"), ToolContext()
        )
        assert found["count"] == 3
        assert found["matches"][0]["groups"] == ["a", "1"]

        replaced = await tool.execute(
            tool.Args(text="a1 b2", pattern=r"\d", operation="replace", replacement="#"),
            ToolContext(),
        )
        assert replaced["result"] == "a# b#"

    async def test_regex_reports_a_bad_pattern(self) -> None:
        from glaze.skills.builtin.text import RegexTool

        tool = RegexTool()
        with pytest.raises(ToolExecutionError, match="invalid regular expression"):
            await tool.execute(tool.Args(text="x", pattern="([unclosed"), ToolContext())

    async def test_json_validate_reports_the_position(self) -> None:
        from glaze.skills.builtin.text import JsonTool

        tool = JsonTool()
        result = await tool.execute(
            tool.Args(text='{"a": }', operation="validate"), ToolContext()
        )
        assert result["valid"] is False
        assert result["line"] == 1

    async def test_json_query_walks_a_path(self) -> None:
        from glaze.skills.builtin.text import JsonTool

        tool = JsonTool()
        result = await tool.execute(
            tool.Args(
                text='{"users": [{"name": "Ana"}, {"name": "Bo"}]}',
                operation="query",
                path="users.1.name",
            ),
            ToolContext(),
        )
        assert result["value"] == "Bo"

    async def test_json_query_names_available_keys_when_missing(self) -> None:
        from glaze.skills.builtin.text import JsonTool

        tool = JsonTool()
        with pytest.raises(ToolExecutionError, match="available"):
            await tool.execute(
                tool.Args(text='{"a": 1}', operation="query", path="b"), ToolContext()
            )

    async def test_diff_reports_change_counts(self) -> None:
        from glaze.skills.builtin.text import DiffTool

        tool = DiffTool()
        result = await tool.execute(
            tool.Args(before="one\ntwo\nthree", after="one\nTWO\nthree"), ToolContext()
        )
        assert result["added_lines"] == 1 and result["removed_lines"] == 1
        assert not result["identical"]

    async def test_count_estimates_reading_time(self) -> None:
        from glaze.skills.builtin.text import CountTool

        tool = CountTool()
        result = await tool.execute(
            tool.Args(text="word " * 440), ToolContext()
        )
        assert result["words"] == 440
        assert result["reading_time_minutes"] == pytest.approx(2.0, abs=0.1)

    async def test_template_reports_unfilled_placeholders(self) -> None:
        from glaze.skills.builtin.text import TemplateTool

        tool = TemplateTool()
        result = await tool.execute(
            tool.Args(template="Hi ${name}, your ${thing} is ready", values={"name": "Ana"}),
            ToolContext(),
        )
        assert result["missing"] == ["thing"]
        assert "Hi Ana" in result["result"]

    async def test_yaml_to_json(self) -> None:
        from glaze.skills.builtin.text import YamlTool

        tool = YamlTool()
        result = await tool.execute(
            tool.Args(text="a: 1\nb:\n  - x\n", operation="to_json"), ToolContext()
        )
        assert json.loads(result["result"]) == {"a": 1, "b": ["x"]}


# --------------------------------------------------------------------------- #
# math
# --------------------------------------------------------------------------- #
class TestMathSkill:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 3 * 4", 14),
            ("(1 + 2) ** 3", 27),
            ("sqrt(16)", 4),
            ("round(pi, 4)", 3.1416),
            ("max(3, 7, 2)", 7),
            ("17 / 100 * 2340", 397.8),
        ],
    )
    async def test_calculate(self, expression: str, expected: float) -> None:
        from glaze.skills.builtin.math import CalculateTool

        tool = CalculateTool()
        result = await tool.execute(tool.Args(expression=expression), ToolContext())
        assert result["result"] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('ls')",
            "().__class__.__mro__",
            "open('/etc/passwd').read()",
            "[].__class__",
            "exec('x=1')",
            "globals()",
        ],
    )
    async def test_evaluator_refuses_code_execution(self, expression: str) -> None:
        """The single most important property of this skill."""
        from glaze.skills.builtin.math import safe_eval

        with pytest.raises(ToolExecutionError):
            safe_eval(expression)

    async def test_evaluator_refuses_huge_exponents(self) -> None:
        from glaze.skills.builtin.math import safe_eval

        with pytest.raises(ToolExecutionError, match="exponent too large"):
            safe_eval("9 ** 999999")

    async def test_division_by_zero_is_reported(self) -> None:
        from glaze.skills.builtin.math import safe_eval

        with pytest.raises(ToolExecutionError, match="division by zero"):
            safe_eval("1 / 0")

    @pytest.mark.parametrize(
        ("value", "source", "target", "expected"),
        [
            (5, "mi", "km", 8.04672),
            (1, "kg", "lb", 2.2046),
            (180, "fahrenheit", "celsius", 82.2222),
            (0, "celsius", "kelvin", 273.15),
            (1, "gb", "mb", 1024),
            (1, "h", "min", 60),
        ],
    )
    async def test_unit_conversion(
        self, value: float, source: str, target: str, expected: float
    ) -> None:
        from glaze.skills.builtin.math import ConvertUnitsTool

        tool = ConvertUnitsTool()
        result = await tool.execute(
            tool.Args(value=value, from_unit=source, to_unit=target), ToolContext()
        )
        assert float(result["result"]) == pytest.approx(expected, rel=1e-3)

    async def test_mismatched_dimensions_are_rejected(self) -> None:
        from glaze.skills.builtin.math import ConvertUnitsTool

        tool = ConvertUnitsTool()
        with pytest.raises(ToolExecutionError, match="not the same kind"):
            await tool.execute(
                tool.Args(value=1, from_unit="kg", to_unit="km"), ToolContext()
            )

    async def test_statistics(self) -> None:
        from glaze.skills.builtin.math import StatisticsTool

        tool = StatisticsTool()
        result = await tool.execute(tool.Args(values=[1, 2, 3, 4, 100]), ToolContext())
        assert result["mean"] == 22
        assert result["median"] == 3
        assert result["max"] == 100

    async def test_percentage_change(self) -> None:
        from glaze.skills.builtin.math import PercentageTool

        tool = PercentageTool()
        result = await tool.execute(
            tool.Args(operation="change", value=100, reference=120), ToolContext()
        )
        assert result["result"] == pytest.approx(20)

    async def test_base_conversion(self) -> None:
        from glaze.skills.builtin.math import BaseConvertTool

        tool = BaseConvertTool()
        result = await tool.execute(
            tool.Args(value="ff", from_base=16, to_base=2), ToolContext()
        )
        assert result["decimal"] == 255
        assert result["result"] == "11111111"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    path = tmp_path / "orders.csv"
    path.write_text(
        "id,region,status,amount\n"
        "1,north,paid,120.50\n"
        "2,south,failed,80.00\n"
        "3,north,paid,240.00\n"
        "4,east,paid,15.25\n"
        "5,south,paid,99.99\n"
    )
    return path


class TestDataSkill:
    async def test_csv_info_profiles_columns(self, csv_file: Path) -> None:
        from glaze.skills.builtin.data import CsvInfoTool

        tool = CsvInfoTool()
        result = await tool.execute(tool.Args(path=str(csv_file)), ToolContext())
        assert result["rows"] == 5
        assert result["columns"] == ["id", "region", "status", "amount"]
        assert result["profile"]["amount"]["type"] == "number"
        assert result["profile"]["region"]["unique"] == 3

    @pytest.mark.parametrize(
        ("filters", "expected"),
        [
            (["status=paid"], 4),
            (["amount>100"], 2),
            (["region~nor"], 2),
            (["status!=paid"], 1),
            (["status=paid", "amount>100"], 2),
        ],
    )
    async def test_csv_filters(self, csv_file: Path, filters: list[str], expected: int) -> None:
        from glaze.skills.builtin.data import CsvQueryTool

        tool = CsvQueryTool()
        result = await tool.execute(
            tool.Args(path=str(csv_file), filters=filters), ToolContext()
        )
        assert result["matched"] == expected

    async def test_csv_filter_on_unknown_column_is_actionable(self, csv_file: Path) -> None:
        from glaze.skills.builtin.data import CsvQueryTool

        tool = CsvQueryTool()
        with pytest.raises(ToolExecutionError, match="available"):
            await tool.execute(
                tool.Args(path=str(csv_file), filters=["ghost=1"]), ToolContext()
            )

    async def test_csv_aggregate_groups(self, csv_file: Path) -> None:
        from glaze.skills.builtin.data import CsvAggregateTool

        tool = CsvAggregateTool()
        result = await tool.execute(
            tool.Args(
                path=str(csv_file), group_by="region", column="amount", operation="sum"
            ),
            ToolContext(),
        )
        totals = {g["group"]: g["value"] for g in result["groups"]}
        assert totals["north"] == pytest.approx(360.5)
        assert totals["east"] == pytest.approx(15.25)

    async def test_csv_write_then_read(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.data import CsvInfoTool, CsvWriteTool

        write = CsvWriteTool()
        target = tmp_path / "out.csv"
        await write.execute(
            write.Args(path=str(target), rows=[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]),
            ToolContext(),
        )
        info = CsvInfoTool()
        result = await info.execute(info.Args(path=str(target)), ToolContext())
        assert result["rows"] == 2

    async def test_sqlite_schema_and_query(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.data import SqliteQueryTool, SqliteSchemaTool

        database = tmp_path / "test.db"
        connection = sqlite3.connect(database)
        connection.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        connection.executemany("INSERT INTO users (name) VALUES (?)", [("Ana",), ("Bo",)])
        connection.commit()
        connection.close()

        schema = SqliteSchemaTool()
        described = await schema.execute(schema.Args(database=str(database)), ToolContext())
        assert described["tables"] == ["users"]
        assert described["schema"]["users"]["rows"] == 2

        query = SqliteQueryTool()
        result = await query.execute(
            query.Args(database=str(database), query="SELECT name FROM users ORDER BY name"),
            ToolContext(),
        )
        assert [r["name"] for r in result["rows"]] == ["Ana", "Bo"]

    async def test_sqlite_refuses_writes_without_permission(self, tmp_path: Path) -> None:
        """A SELECT-shaped tool must not quietly accept a DELETE."""
        from glaze.skills.builtin.data import SqliteQueryTool

        database = tmp_path / "test.db"
        sqlite3.connect(database).execute("CREATE TABLE t (x INTEGER)")

        tool = SqliteQueryTool()
        with pytest.raises(ToolExecutionError, match="allow_write"):
            await tool.execute(
                tool.Args(database=str(database), query="DELETE FROM t"), ToolContext()
            )

    async def test_convert_csv_to_json(self, csv_file: Path, tmp_path: Path) -> None:
        from glaze.skills.builtin.data import ConvertDataTool

        tool = ConvertDataTool()
        target = tmp_path / "orders.json"
        result = await tool.execute(
            tool.Args(source=str(csv_file), destination=str(target), to_format="json"),
            ToolContext(),
        )
        assert result["records"] == 5
        assert len(json.loads(target.read_text())) == 5


# --------------------------------------------------------------------------- #
# security
# --------------------------------------------------------------------------- #
class TestSecuritySkill:
    async def test_generated_password_is_strong_and_redacted(self) -> None:
        from glaze.safety.redaction import get_redactor
        from glaze.skills.builtin.security import GeneratePasswordTool

        tool = GeneratePasswordTool()
        result = await tool.execute(tool.Args(length=24), ToolContext())
        assert len(result["password"]) == 24
        assert result["entropy_bits"] > 80
        # Registered with the redactor, so it cannot reach a log file.
        assert result["password"] not in get_redactor().redact(f"leak {result['password']}")

    async def test_passphrase_style(self) -> None:
        from glaze.skills.builtin.security import GeneratePasswordTool

        tool = GeneratePasswordTool()
        result = await tool.execute(tool.Args(style="passphrase", words=4), ToolContext())
        assert result["password"].count("-") == 3

    @pytest.mark.parametrize(
        ("password", "expected"),
        [("password", "very weak"), ("abc", "very weak"), ("Tr0ub4dor&3xKcd!Longer", "very strong")],
    )
    async def test_password_strength(self, password: str, expected: str) -> None:
        from glaze.skills.builtin.security import PasswordStrengthTool

        tool = PasswordStrengthTool()
        result = await tool.execute(tool.Args(password=password), ToolContext())
        assert result["verdict"] == expected

    async def test_hash_and_verify_a_file(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.security import HashFileTool, VerifyChecksumTool

        target = tmp_path / "data.bin"
        target.write_bytes(b"glaze" * 1000)

        hasher = HashFileTool()
        digest = await hasher.execute(hasher.Args(path=str(target)), ToolContext())

        verifier = VerifyChecksumTool()
        good = await verifier.execute(
            verifier.Args(path=str(target), expected=digest["hash"]), ToolContext()
        )
        bad = await verifier.execute(
            verifier.Args(path=str(target), expected="0" * 64), ToolContext()
        )
        assert good["matches"] is True
        assert bad["matches"] is False
        assert "MISMATCH" in bad["summary"]

    async def test_checksum_algorithm_is_inferred_from_length(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.security import VerifyChecksumTool

        target = tmp_path / "x.txt"
        target.write_text("hello")
        tool = VerifyChecksumTool()
        result = await tool.execute(
            tool.Args(path=str(target), expected="5d41402abc4b2a76b9719d911017c592"),
            ToolContext(),
        )
        assert result["algorithm"] == "md5"
        assert result["matches"] is True

    async def test_decode_jwt_reads_claims_without_verifying(self) -> None:
        import base64

        from glaze.skills.builtin.security import DecodeJwtTool

        def _encode(payload: dict) -> str:
            raw = json.dumps(payload).encode()
            return base64.urlsafe_b64encode(raw).decode().rstrip("=")

        token = f"{_encode({'alg': 'HS256'})}.{_encode({'sub': 'ana', 'exp': 1700000000})}.sig"
        tool = DecodeJwtTool()
        result = await tool.execute(tool.Args(token=token), ToolContext())
        assert result["claims"]["sub"] == "ana"
        assert result["signature_verified"] is False
        assert "NOT verified" in result["summary"]

    async def test_hmac_verify(self) -> None:
        from glaze.skills.builtin.security import HmacTool

        tool = HmacTool()
        signed = await tool.execute(tool.Args(message="hello", key="k" * 12), ToolContext())
        verified = await tool.execute(
            tool.Args(message="hello", key="k" * 12, expected=signed["signature"]), ToolContext()
        )
        assert verified["matches"] is True

    async def test_scan_secrets_reports_without_echoing_them(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.security import ScanSecretsTool

        leaked = "sk-abcdefghijklmnopqrstuvwxyz1234567890"
        (tmp_path / "config.py").write_text(f'OPENAI_KEY = "{leaked}"\n')

        tool = ScanSecretsTool()
        result = await tool.execute(tool.Args(directory=str(tmp_path)), ToolContext())
        assert result["count"] >= 1
        assert leaked not in json.dumps(result)  # the secret itself is never returned


# --------------------------------------------------------------------------- #
# git
# --------------------------------------------------------------------------- #
@pytest.fixture
async def repository(tmp_path: Path) -> Path:
    """A small real repository with two commits."""
    root = tmp_path / "repo"
    root.mkdir()
    await run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
    await run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    await run(["git", "config", "user.name", "Test"], cwd=root, check=True)

    (root / "README.md").write_text("# Demo\n\nfirst\n")
    await run(["git", "add", "."], cwd=root, check=True)
    await run(["git", "commit", "-q", "-m", "initial commit"], cwd=root, check=True)

    (root / "app.py").write_text("def hello():\n    return 'world'\n")
    await run(["git", "add", "."], cwd=root, check=True)
    await run(["git", "commit", "-q", "-m", "add app"], cwd=root, check=True)
    return root


@pytest.mark.skipif(not have("shutil"), reason="always available")
class TestGitSkill:
    async def test_status_on_a_clean_tree(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitStatusTool

        tool = GitStatusTool()
        result = await tool.execute(
            tool.args_model(), ToolContext(workspace=repository)
        )
        assert result["branch"] == "main"
        assert result["clean"] is True

    async def test_status_sees_modifications(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitStatusTool

        (repository / "README.md").write_text("# Demo\n\nchanged\n")
        (repository / "new.txt").write_text("hi")

        tool = GitStatusTool()
        result = await tool.execute(tool.args_model(), ToolContext(workspace=repository))
        assert not result["clean"]
        assert [f["path"] for f in result["unstaged"]] == ["README.md"]
        assert result["untracked"] == ["new.txt"]

    async def test_log_lists_commits_newest_first(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitLogTool

        tool = GitLogTool()
        result = await tool.execute(tool.Args(limit=10), ToolContext(workspace=repository))
        assert result["count"] == 2
        assert result["commits"][0]["subject"] == "add app"

    async def test_diff_shows_changes(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitDiffTool

        (repository / "app.py").write_text("def hello():\n    return 'glaze'\n")
        tool = GitDiffTool()
        result = await tool.execute(tool.Args(), ToolContext(workspace=repository))
        assert "glaze" in result["diff"]

    async def test_branches_marks_the_current_one(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitBranchesTool

        tool = GitBranchesTool()
        result = await tool.execute(tool.Args(), ToolContext(workspace=repository))
        assert result["current"] == "main"
        assert any(b["current"] for b in result["branches"])

    async def test_search_finds_tracked_content(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitSearchTool

        tool = GitSearchTool()
        result = await tool.execute(
            tool.Args(query="hello"), ToolContext(workspace=repository)
        )
        assert result["count"] >= 1

    async def test_search_with_no_matches_is_not_an_error(self, repository: Path) -> None:
        """`git grep` exits 1 when nothing matches; that is not a failure."""
        from glaze.skills.builtin.git import GitSearchTool

        tool = GitSearchTool()
        result = await tool.execute(
            tool.Args(query="zzz-nothing-here"), ToolContext(workspace=repository)
        )
        assert result["count"] == 0

    async def test_commit_creates_a_revision(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitCommitTool, GitLogTool

        (repository / "third.txt").write_text("more")
        commit = GitCommitTool()
        result = await commit.execute(
            commit.Args(message="add third file", paths=["third.txt"]),
            ToolContext(workspace=repository),
        )
        assert result["commit"]

        log = GitLogTool()
        history = await log.execute(log.Args(limit=1), ToolContext(workspace=repository))
        assert history["commits"][0]["subject"] == "add third file"

    async def test_commit_with_nothing_staged_is_actionable(self, repository: Path) -> None:
        from glaze.skills.builtin.git import GitCommitTool

        tool = GitCommitTool()
        with pytest.raises(ToolExecutionError, match="nothing to commit"):
            await tool.execute(
                tool.Args(message="empty"), ToolContext(workspace=repository)
            )

    async def test_outside_a_repository_is_explained(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.git import GitStatusTool

        plain = tmp_path / "not-a-repo"
        plain.mkdir()
        tool = GitStatusTool()
        with pytest.raises(ToolExecutionError, match="not inside a git repository"):
            await tool.execute(tool.args_model(), ToolContext(workspace=plain))

    def test_read_and_write_permissions_are_separate(self) -> None:
        from glaze.skills.builtin.git import GitCommitTool, GitStatusTool

        assert GitStatusTool.permissions == frozenset({Permission.VCS_READ})
        assert Permission.VCS_WRITE in GitCommitTool.permissions


# --------------------------------------------------------------------------- #
# code
# --------------------------------------------------------------------------- #
class TestCodeSkill:
    @pytest.fixture
    def project(self, tmp_path: Path) -> Path:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text(
            '"""Module docstring."""\n\n\n'
            "class Widget:\n"
            '    """A widget."""\n\n'
            "    def render(self):\n"
            "        return 1\n\n\n"
            "def build():\n"
            '    """Build it."""\n'
            "    # TODO: handle errors\n"
            "    return Widget()\n"
        )
        (tmp_path / "node_modules").mkdir()
        (tmp_path / "node_modules" / "junk.py").write_text("x = 1\n" * 500)
        return tmp_path

    async def test_stats_skip_dependency_directories(self, project: Path) -> None:
        from glaze.skills.builtin.code import CodeStatsTool

        tool = CodeStatsTool()
        result = await tool.execute(tool.Args(directory=str(project)), ToolContext())
        assert result["languages"]["Python"]["files"] == 1  # node_modules ignored

    async def test_symbols_lists_classes_and_methods(self, project: Path) -> None:
        from glaze.skills.builtin.code import CodeSymbolsTool

        tool = CodeSymbolsTool()
        result = await tool.execute(
            tool.Args(path=str(project / "src" / "main.py")), ToolContext()
        )
        names = {s["name"]: s["kind"] for s in result["symbols"]}
        assert names["Widget"] == "class"
        assert names["Widget.render"] == "method"
        assert names["build"] == "function"

    async def test_symbols_reports_a_syntax_error(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.code import CodeSymbolsTool

        broken = tmp_path / "broken.py"
        broken.write_text("def f(:\n")
        tool = CodeSymbolsTool()
        with pytest.raises(ToolExecutionError, match="syntax error"):
            await tool.execute(tool.Args(path=str(broken)), ToolContext())

    async def test_find_definition(self, project: Path) -> None:
        from glaze.skills.builtin.code import CodeFindDefinitionTool

        tool = CodeFindDefinitionTool()
        result = await tool.execute(
            tool.Args(symbol="Widget", directory=str(project)), ToolContext()
        )
        assert result["count"] >= 1
        assert "main.py" in result["definitions"][0]["path"]

    async def test_todos_are_collected(self, project: Path) -> None:
        from glaze.skills.builtin.code import CodeTodosTool

        tool = CodeTodosTool()
        result = await tool.execute(tool.Args(directory=str(project)), ToolContext())
        assert result["count"] == 1
        assert result["items"][0]["kind"] == "TODO"

    async def test_dependencies_read_pyproject(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.code import CodeDependenciesTool

        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "x"\nrequires-python = ">=3.11"\n'
            'dependencies = ["pydantic", "httpx"]\n'
        )
        tool = CodeDependenciesTool()
        result = await tool.execute(tool.Args(directory=str(tmp_path)), ToolContext())
        assert result["manifests"]["python"]["dependencies"] == ["pydantic", "httpx"]


# --------------------------------------------------------------------------- #
# tasks / notes / contacts
# --------------------------------------------------------------------------- #
class TestTasksSkill:
    @pytest.fixture
    async def skill(self, tmp_path: Path):
        from glaze.skills.builtin.tasks import TasksSkill

        instance = TasksSkill()
        await instance.setup(SkillContext(settings={"path": str(tmp_path / "tasks.json")}))
        return instance

    def _tool(self, skill, name: str):
        return next(t for t in skill.tools if t.name == name)

    async def test_add_and_list(self, skill) -> None:
        add, listing = self._tool(skill, "add"), self._tool(skill, "list")
        await add.execute(add.Args(title="call the dentist"), ToolContext())
        result = await listing.execute(listing.Args(), ToolContext())
        assert result["count"] == 1
        assert "dentist" in result["summary"]

    async def test_overdue_is_flagged(self, skill) -> None:
        add, listing = self._tool(skill, "add"), self._tool(skill, "list")
        await add.execute(add.Args(title="late thing", due="2020-01-01"), ToolContext())
        result = await listing.execute(listing.Args(status="overdue"), ToolContext())
        assert result["count"] == 1
        assert "OVERDUE" in result["summary"]

    async def test_complete_by_title(self, skill) -> None:
        add, done, listing = (self._tool(skill, n) for n in ("add", "complete", "list"))
        await add.execute(add.Args(title="water the plants"), ToolContext())
        await done.execute(done.Args(title="plants"), ToolContext())
        assert (await listing.execute(listing.Args(status="open"), ToolContext()))["count"] == 0
        assert (await listing.execute(listing.Args(status="done"), ToolContext()))["count"] == 1

    async def test_ambiguous_title_asks_for_an_id(self, skill) -> None:
        add, done = self._tool(skill, "add"), self._tool(skill, "complete")
        await add.execute(add.Args(title="review the report"), ToolContext())
        await add.execute(add.Args(title="review the budget"), ToolContext())
        with pytest.raises(ToolExecutionError, match="pass an id"):
            await done.execute(done.Args(title="review"), ToolContext())

    async def test_summary_counts_are_disjoint(self, skill) -> None:
        """Overdue items must not also be counted as due today."""
        add, summary = self._tool(skill, "add"), self._tool(skill, "summary")
        await add.execute(add.Args(title="old", due="2020-01-01"), ToolContext())
        result = await summary.execute(None, ToolContext())
        assert result["overdue"] == 1
        assert result["due_today"] == 0

    async def test_unparsable_due_date_is_actionable(self, skill) -> None:
        add = self._tool(skill, "add")
        with pytest.raises(ToolExecutionError, match="could not understand"):
            await add.execute(add.Args(title="x", due="whenever-ish"), ToolContext())

    async def test_priority_ordering(self, skill) -> None:
        add, listing = self._tool(skill, "add"), self._tool(skill, "list")
        await add.execute(add.Args(title="low one", priority="low"), ToolContext())
        await add.execute(add.Args(title="urgent one", priority="urgent"), ToolContext())
        result = await listing.execute(listing.Args(), ToolContext())
        assert result["tasks"][0]["title"] == "urgent one"


class TestNotesSkill:
    @pytest.fixture
    async def skill(self, tmp_path: Path):
        from glaze.skills.builtin.notes import NotesSkill

        instance = NotesSkill()
        await instance.setup(SkillContext(settings={"directory": str(tmp_path / "notes")}))
        return instance

    def _tool(self, skill, name: str):
        return next(t for t in skill.tools if t.name == name)

    async def test_create_and_read(self, skill) -> None:
        create, read = self._tool(skill, "create"), self._tool(skill, "read")
        note = await create.execute(
            create.Args(title="Wifi", body="The password is swordfish #home"), ToolContext()
        )
        loaded = await read.execute(read.Args(id=note["id"]), ToolContext())
        assert "swordfish" in loaded["body"]

    async def test_notes_are_plain_markdown_files(self, skill, tmp_path: Path) -> None:
        create = self._tool(skill, "create")
        note = await create.execute(create.Args(title="Plain", body="body text"), ToolContext())
        content = Path(note["path"]).read_text()
        assert content.startswith("# Plain")
        assert "body text" in content

    async def test_tags_are_extracted_from_the_body(self, skill) -> None:
        create, tags = self._tool(skill, "create"), self._tool(skill, "tags")
        await create.execute(create.Args(title="A", body="text #work #urgent"), ToolContext())
        result = await tags.execute(None, ToolContext())
        assert set(result["tags"]) == {"work", "urgent"}

    async def test_search_returns_matching_lines(self, skill) -> None:
        create, search = self._tool(skill, "create"), self._tool(skill, "search")
        await create.execute(
            create.Args(title="Meeting", body="line one\nthe budget is 40k\nline three"),
            ToolContext(),
        )
        result = await search.execute(search.Args(query="budget"), ToolContext())
        assert result["count"] == 1
        assert "40k" in result["summary"]

    async def test_append_keeps_existing_content(self, skill) -> None:
        create, append, read = (self._tool(skill, n) for n in ("create", "append", "read"))
        note = await create.execute(create.Args(title="Shopping", body="- milk"), ToolContext())
        await append.execute(append.Args(id=note["id"], text="- bread"), ToolContext())
        loaded = await read.execute(read.Args(id=note["id"]), ToolContext())
        assert "milk" in loaded["body"] and "bread" in loaded["body"]

    async def test_missing_note_is_actionable(self, skill) -> None:
        read = self._tool(skill, "read")
        with pytest.raises(ToolExecutionError, match=r"notes\.search"):
            await read.execute(read.Args(id="nope"), ToolContext())


class TestContactsSkill:
    @pytest.fixture
    async def skill(self, tmp_path: Path):
        from glaze.skills.builtin.contacts import ContactsSkill

        instance = ContactsSkill()
        await instance.setup(SkillContext(settings={"path": str(tmp_path / "contacts.json")}))
        return instance

    def _tool(self, skill, name: str):
        return next(t for t in skill.tools if t.name == name)

    async def test_add_and_find(self, skill) -> None:
        add, find = self._tool(skill, "add"), self._tool(skill, "find")
        await add.execute(
            add.Args(name="Ana Silva", email="ana@example.com", company="Acme"), ToolContext()
        )
        result = await find.execute(find.Args(query="acme"), ToolContext())
        assert result["count"] == 1
        assert result["contacts"][0]["name"] == "Ana Silva"

    async def test_invalid_email_is_rejected(self, skill) -> None:
        add = self._tool(skill, "add")
        with pytest.raises(ToolExecutionError, match="email address"):
            await add.execute(add.Args(name="X", email="not-an-email"), ToolContext())

    async def test_export_produces_vcard(self, skill, tmp_path: Path) -> None:
        add, export = self._tool(skill, "add"), self._tool(skill, "export")
        await add.execute(
            add.Args(name="Bo Chen", email="bo@example.com", phone="+1555"), ToolContext()
        )
        target = tmp_path / "out.vcf"
        await export.execute(export.Args(path=str(target)), ToolContext())
        content = target.read_text()
        assert "BEGIN:VCARD" in content and "FN:Bo Chen" in content

    async def test_upcoming_birthdays(self, skill) -> None:
        from datetime import date, timedelta

        add, birthdays = self._tool(skill, "add"), self._tool(skill, "birthdays")
        soon = date.today() + timedelta(days=10)
        await add.execute(
            add.Args(name="Cara", birthday=f"1990-{soon.month:02d}-{soon.day:02d}"), ToolContext()
        )
        result = await birthdays.execute(birthdays.Args(within_days=30), ToolContext())
        assert result["count"] == 1
        assert result["birthdays"][0]["name"] == "Cara"

    def test_contacts_are_not_granted_by_default(self) -> None:
        """Other people's details stay opt-in."""
        from glaze.config.schema import SafetyConfig

        assert Permission.CONTACTS not in SafetyConfig().granted_permissions()


# --------------------------------------------------------------------------- #
# network / github / feeds
# --------------------------------------------------------------------------- #
class TestNetworkSkill:
    async def test_parse_url(self) -> None:
        from glaze.skills.builtin.network import UrlParseTool

        tool = UrlParseTool()
        result = await tool.execute(
            tool.Args(url="https://example.com:8443/a/b?x=1&y=2#frag"), ToolContext()
        )
        assert result["host"] == "example.com"
        assert result["port"] == 8443
        assert result["query"] == {"x": "1", "y": "2"}

    async def test_dns_resolves_localhost(self) -> None:
        from glaze.skills.builtin.network import DnsLookupTool

        tool = DnsLookupTool()
        result = await tool.execute(tool.Args(host="localhost"), ToolContext())
        assert "127.0.0.1" in result["ipv4"] or result["ipv6"]

    async def test_dns_failure_is_actionable(self) -> None:
        from glaze.skills.builtin.network import DnsLookupTool

        tool = DnsLookupTool()
        with pytest.raises(ToolExecutionError, match="could not resolve"):
            await tool.execute(
                tool.Args(host="this-host-definitely-does-not-exist.invalid"), ToolContext()
            )

    async def test_closed_port_reports_why(self) -> None:
        from glaze.skills.builtin.network import CheckPortTool

        tool = CheckPortTool()
        result = await tool.execute(
            tool.Args(host="127.0.0.1", port=9, timeout=2), ToolContext()
        )
        assert result["open"] is False
        assert result["reason"]

    async def test_open_port_is_detected(self) -> None:
        import asyncio

        from glaze.skills.builtin.network import CheckPortTool

        server = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            tool = CheckPortTool()
            result = await tool.execute(
                tool.Args(host="127.0.0.1", port=port, timeout=3), ToolContext()
            )
            assert result["open"] is True
        finally:
            server.close()
            await server.wait_closed()

    async def test_local_network_reports_hostname(self) -> None:
        from glaze.skills.builtin.network import LocalNetworkTool

        result = await LocalNetworkTool().execute(None, ToolContext())
        assert result["hostname"]


class TestGitHubSkill:
    @pytest.fixture
    def client(self, http: FakeHttpClient):
        from glaze.skills.builtin.github import GitHubClient

        return GitHubClient(http, None)

    @pytest.mark.parametrize(
        "reference",
        ["owner/repo", "https://github.com/owner/repo", "git@github.com:owner/repo.git"],
    )
    def test_repo_reference_forms(self, reference: str) -> None:
        from glaze.skills.builtin.github import _split_repo

        assert _split_repo(reference) == ("owner", "repo")

    def test_bad_repo_reference_is_rejected(self) -> None:
        from glaze.skills.builtin.github import _split_repo

        with pytest.raises(ToolExecutionError, match="owner/repo"):
            _split_repo("nonsense")

    async def test_repo_info(self, client, http: FakeHttpClient) -> None:
        from glaze.skills.builtin.github import RepoInfoTool

        http.route(
            "GET /repos/owner/repo",
            {
                "full_name": "owner/repo",
                "description": "A demo",
                "stargazers_count": 1234,
                "forks_count": 56,
                "open_issues_count": 7,
                "language": "Python",
                "license": {"spdx_id": "MIT"},
                "pushed_at": "2026-01-15T00:00:00Z",
                "archived": False,
            },
        )
        tool = RepoInfoTool(client)
        result = await tool.execute(tool.Args(repo="owner/repo"), ToolContext())
        assert result["stars"] == 1234
        assert "MIT" in result["summary"]

    async def test_issues_exclude_pull_requests(self, client, http: FakeHttpClient) -> None:
        from glaze.skills.builtin.github import ListIssuesTool

        http.route(
            "GET /repos/owner/repo/issues",
            [
                {"number": 1, "title": "A bug", "state": "open", "user": {"login": "ana"},
                 "labels": [{"name": "bug"}], "comments": 2},
                {"number": 2, "title": "A PR", "state": "open", "user": {"login": "bo"},
                 "labels": [], "comments": 0, "pull_request": {"url": "..."}},
            ],
        )
        tool = ListIssuesTool(client)
        result = await tool.execute(tool.Args(repo="owner/repo"), ToolContext())
        assert result["count"] == 1
        assert result["issues"][0]["title"] == "A bug"

    async def test_404_explains_private_repositories(self, client, http: FakeHttpClient) -> None:
        from glaze.core.http import HttpResponse
        from glaze.skills.builtin.github import RepoInfoTool

        http.route("GET /repos/owner/secret", HttpResponse(status=404, content=b"{}"))
        tool = RepoInfoTool(client)
        with pytest.raises(ToolExecutionError, match="private"):
            await tool.execute(tool.Args(repo="owner/secret"), ToolContext())

    async def test_code_search_requires_a_token(self, client) -> None:
        from glaze.skills.builtin.github import SearchCodeTool

        tool = SearchCodeTool(client)
        with pytest.raises(ToolExecutionError, match="token"):
            await tool.execute(tool.Args(query="x"), ToolContext())


class TestFeedsSkill:
    RSS = """<?xml version="1.0"?>
    <rss version="2.0"><channel>
      <title>Demo Feed</title><link>https://example.com</link>
      <description>A demo</description>
      <item><title>First post</title><link>https://example.com/1</link>
        <pubDate>Mon, 10 Aug 2026 10:00:00 GMT</pubDate>
        <description>&lt;p&gt;Hello world&lt;/p&gt;</description></item>
      <item><title>Second post</title><link>https://example.com/2</link></item>
    </channel></rss>"""

    ATOM = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Atom Demo</title>
      <link href="https://example.com"/>
      <entry><title>Atom entry</title><link href="https://example.com/a"/>
        <updated>2026-08-10T10:00:00Z</updated>
        <summary>Some text</summary></entry>
    </feed>"""

    def test_parses_rss(self) -> None:
        from glaze.skills.builtin.feeds import _parse_feed

        feed = _parse_feed(self.RSS)
        assert feed["title"] == "Demo Feed"
        assert len(feed["entries"]) == 2
        assert feed["entries"][0]["title"] == "First post"
        assert "Hello world" in feed["entries"][0]["summary"]

    def test_parses_atom(self) -> None:
        from glaze.skills.builtin.feeds import _parse_feed

        feed = _parse_feed(self.ATOM)
        assert feed["title"] == "Atom Demo"
        assert feed["entries"][0]["link"] == "https://example.com/a"

    def test_rejects_non_feed_xml(self) -> None:
        from glaze.skills.builtin.feeds import _parse_feed

        with pytest.raises(ToolExecutionError, match="neither RSS nor Atom"):
            _parse_feed("<html><body>not a feed</body></html>")

    def test_rejects_malformed_xml(self) -> None:
        from glaze.skills.builtin.feeds import _parse_feed

        with pytest.raises(ToolExecutionError, match="not valid XML"):
            _parse_feed("<rss><channel><title>unclosed")

    async def test_fetch_uses_the_http_client(self, http: FakeHttpClient) -> None:
        from glaze.core.http import HttpResponse
        from glaze.skills.builtin.feeds import FetchFeedTool

        http.route("GET example.com/feed", HttpResponse(status=200, content=self.RSS.encode()))
        tool = FetchFeedTool(http)
        result = await tool.execute(
            tool.Args(url="https://example.com/feed"), ToolContext()
        )
        assert result["feed"] == "Demo Feed"
        assert result["count"] == 2


# --------------------------------------------------------------------------- #
# environment / packages / docker
# --------------------------------------------------------------------------- #
class TestEnvironmentSkill:
    async def test_variable_lookup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from glaze.skills.builtin.environment import EnvVarsTool

        monkeypatch.setenv("GLAZE_TEST_VALUE", "hello")
        tool = EnvVarsTool()
        result = await tool.execute(tool.Args(name="GLAZE_TEST_VALUE"), ToolContext())
        assert result["set"] is True and result["value"] == "hello"

    async def test_credential_values_are_masked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Listing the environment must not leak a token into a transcript."""
        from glaze.skills.builtin.environment import EnvVarsTool

        monkeypatch.setenv("GLAZE_TEST_API_KEY", "super-secret-value")
        tool = EnvVarsTool()
        result = await tool.execute(tool.Args(name="GLAZE_TEST_API_KEY"), ToolContext())
        assert "super-secret-value" not in json.dumps(result)
        assert result["set"] is True

    async def test_path_flags_missing_entries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from glaze.skills.builtin.environment import PathTool

        monkeypatch.setenv("PATH", "/usr/bin:/definitely/not/here:/usr/bin")
        result = await PathTool().execute(None, ToolContext())
        assert "/definitely/not/here" in result["missing"]
        assert "/usr/bin" in result["duplicates"]

    async def test_which_finds_python(self) -> None:
        from glaze.skills.builtin.environment import WhichTool

        tool = WhichTool()
        result = await tool.execute(tool.Args(command="python3"), ToolContext())
        assert result["found"] is True

    async def test_python_environment(self) -> None:
        from glaze.skills.builtin.environment import PythonEnvTool

        result = await PythonEnvTool().execute(None, ToolContext())
        assert result["version"]
        assert result["executable"]


class TestPackagesSkill:
    async def test_list_python_packages(self) -> None:
        from glaze.skills.builtin.packages import ListPackagesTool

        tool = ListPackagesTool()
        result = await tool.execute(
            tool.Args(manager="pip", filter="pydantic"), ToolContext()
        )
        assert any(p["name"].lower() == "pydantic" for p in result["packages"])

    def test_install_needs_its_own_permission(self) -> None:
        from glaze.skills.builtin.packages import InstallPackageTool, ListPackagesTool

        assert Permission.PACKAGE_MANAGE in InstallPackageTool.permissions
        assert Permission.PACKAGE_MANAGE not in ListPackagesTool.permissions


class TestDockerSkill:
    async def test_missing_daemon_is_explained(self) -> None:
        """The container has docker installed but no running daemon."""
        import shutil

        from glaze.skills.builtin.docker import DockerPsTool

        if not shutil.which("docker"):
            pytest.skip("docker binary not present")
        tool = DockerPsTool()
        with pytest.raises(ToolExecutionError, match=r"daemon|permission"):
            await tool.execute(tool.Args(), ToolContext())

    def test_exec_requires_shell_permission(self) -> None:
        from glaze.skills.builtin.docker import DockerExecTool

        assert Permission.SHELL_EXEC in DockerExecTool.permissions


# --------------------------------------------------------------------------- #
# ai (driven by the scripted provider)
# --------------------------------------------------------------------------- #
class TestAiSkill:
    async def test_summarise_uses_the_model(self, router, scripted) -> None:
        from glaze.skills.builtin.ai import SummariseTool

        scripted.push("• point one\n• point two")
        tool = SummariseTool()
        result = await tool.execute(
            tool.Args(text="a long document " * 50), ToolContext(llm=router)
        )
        assert "point one" in result["summary"]

    async def test_classify_validates_the_label(self, router, scripted) -> None:
        from glaze.skills.builtin.ai import ClassifyTool

        scripted.push('{"label": "urgent", "confidence": 0.9, "reason": "deadline today"}')
        tool = ClassifyTool()
        result = await tool.execute(
            tool.Args(text="reply by 5pm", labels=["urgent", "normal"]), ToolContext(llm=router)
        )
        assert result["label"] == "urgent"
        assert result["confidence"] == 0.9

    async def test_classify_rejects_an_invented_label(self, router, scripted) -> None:
        from glaze.skills.builtin.ai import ClassifyTool

        scripted.push('{"label": "something else", "confidence": 1}')
        tool = ClassifyTool()
        with pytest.raises(ToolExecutionError, match="not one of"):
            await tool.execute(
                tool.Args(text="x", labels=["a", "b"]), ToolContext(llm=router)
            )

    async def test_extract_reports_missing_fields(self, router, scripted) -> None:
        from glaze.skills.builtin.ai import ExtractStructuredTool

        scripted.push('{"total": "42.00", "due_date": null}')
        tool = ExtractStructuredTool()
        result = await tool.execute(
            tool.Args(
                text="Invoice total 42.00",
                fields={"total": "amount due", "due_date": "when payment is due"},
            ),
            ToolContext(llm=router),
        )
        assert result["data"]["total"] == "42.00"
        assert result["missing"] == ["due_date"]

    async def test_answer_from_marks_unanswerable_questions(self, router, scripted) -> None:
        from glaze.skills.builtin.ai import AnswerFromTool

        scripted.push("Not stated in the source.")
        tool = AnswerFromTool()
        result = await tool.execute(
            tool.Args(question="What is the notice period?", context="Unrelated text."),
            ToolContext(llm=router),
        )
        assert result["answered"] is False

    async def test_missing_model_is_actionable(self) -> None:
        from glaze.skills.builtin.ai import SummariseTool

        tool = SummariseTool()
        with pytest.raises(ToolExecutionError, match="no language model"):
            await tool.execute(tool.Args(text="x"), ToolContext(llm=None))


# --------------------------------------------------------------------------- #
# images / documents (skipped without their optional dependency)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not have("PIL"), reason="Pillow is not installed")
class TestImagesSkill:
    @pytest.fixture
    def image(self, tmp_path: Path) -> Path:
        from PIL import Image

        path = tmp_path / "test.png"
        Image.new("RGB", (400, 200), (120, 60, 200)).save(path)
        return path

    async def test_info(self, image: Path) -> None:
        from glaze.skills.builtin.images import ImageInfoTool

        tool = ImageInfoTool()
        result = await tool.execute(tool.Args(path=str(image)), ToolContext())
        assert result["width"] == 400 and result["height"] == 200
        assert result["format"] == "PNG"

    async def test_resize_preserves_aspect_ratio(self, image: Path) -> None:
        from glaze.skills.builtin.images import ResizeImageTool

        tool = ResizeImageTool()
        result = await tool.execute(
            tool.Args(path=str(image), max_dimension=100), ToolContext()
        )
        assert result.output["new_size"] == [100, 50]

    async def test_resize_does_not_upscale_by_default(self, image: Path) -> None:
        from glaze.skills.builtin.images import ResizeImageTool

        tool = ResizeImageTool()
        result = await tool.execute(
            tool.Args(path=str(image), max_dimension=4000), ToolContext()
        )
        assert result.output["new_size"] == [400, 200]

    async def test_convert_to_jpeg_flattens_alpha(self, tmp_path: Path) -> None:
        from PIL import Image

        from glaze.skills.builtin.images import ConvertImageTool

        source = tmp_path / "alpha.png"
        Image.new("RGBA", (50, 50), (255, 0, 0, 128)).save(source)
        tool = ConvertImageTool()
        result = await tool.execute(
            tool.Args(path=str(source), to_format="jpeg"), ToolContext()
        )
        assert Path(result.output["destination"]).exists()

    async def test_crop_to_square(self, image: Path) -> None:
        from PIL import Image

        from glaze.skills.builtin.images import CropImageTool

        tool = CropImageTool()
        result = await tool.execute(
            tool.Args(path=str(image), square=True), ToolContext()
        )
        with Image.open(result.output["destination"]) as cropped:
            assert cropped.width == cropped.height == 200


@pytest.mark.skipif(not have("pypdf"), reason="pypdf is not installed")
class TestDocumentsSkill:
    async def test_missing_file_is_actionable(self, tmp_path: Path) -> None:
        from glaze.skills.builtin.documents import PdfInfoTool

        tool = PdfInfoTool()
        with pytest.raises(ToolExecutionError, match="does not exist"):
            await tool.execute(tool.Args(path=str(tmp_path / "nope.pdf")), ToolContext())


class TestDocumentsWithoutDependency:
    @pytest.mark.skipif(have("pypdf"), reason="pypdf is installed")
    async def test_missing_dependency_gives_an_install_hint(self, tmp_path: Path) -> None:
        from glaze.core.errors import DependencyMissing
        from glaze.skills.builtin.documents import PdfInfoTool

        target = tmp_path / "x.pdf"
        target.write_bytes(b"%PDF-1.4\n")
        tool = PdfInfoTool()
        with pytest.raises(DependencyMissing, match="pypdf"):
            await tool.execute(tool.Args(path=str(target)), ToolContext())


# --------------------------------------------------------------------------- #
# cross-cutting
# --------------------------------------------------------------------------- #
class TestSkillCatalogue:
    async def test_every_skill_loads(self, config) -> None:
        from glaze.config.schema import SkillsConfig
        from glaze.skills.loader import SkillLoader
        from glaze.tools.registry import ToolRegistry

        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        loaded = await loader.load_all()

        assert loader.failures == []
        assert len(loaded) >= 51
        assert len(registry) >= 369

    async def test_new_skills_are_present(self, config) -> None:
        from glaze.config.schema import SkillsConfig
        from glaze.skills.loader import SkillLoader
        from glaze.tools.registry import ToolRegistry

        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        await loader.load_all()
        names = set(loader.loaded)
        for expected in (
            "git", "code", "packages", "docker", "environment", "text", "math",
            "data", "security", "network", "github", "feeds", "notes", "tasks",
            "contacts", "images", "documents", "ai", "undo", "jobs",
            "services", "power", "hardware", "registry", "files", "webauto",
            "binary", "disasm", "build", "quality", "advisor", "edit", "lsp", "debug", "suggestions",
        ):
            assert expected in names, f"{expected} did not load"

    async def test_every_tool_has_a_usable_schema(self, config) -> None:
        """A tool the model cannot call is worse than no tool."""
        from glaze.config.schema import SkillsConfig
        from glaze.skills.loader import SkillLoader
        from glaze.tools.registry import ToolRegistry

        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        await loader.load_all()

        for tool in registry.all():
            schema = tool.schema()
            assert schema.name and "." in schema.name, f"{tool} has no namespaced name"
            assert len(schema.description) > 20, f"{schema.name} has a thin description"
            assert schema.parameters.get("type") == "object", f"{schema.name} has a bad schema"
            # $ref survives only if inlining failed, and several APIs reject it.
            assert "$defs" not in json.dumps(schema.parameters), f"{schema.name} leaks $defs"

    async def test_declared_permissions_are_real(self, config) -> None:
        from glaze.config.schema import SkillsConfig
        from glaze.skills.loader import SkillLoader
        from glaze.tools.registry import ToolRegistry

        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        await loader.load_all()
        for tool in registry.all():
            for permission in tool.permissions:
                assert isinstance(permission, Permission)
