"""Anchor resolution, edit application and change-set transactions.

This is the subsystem where a bug destroys the user's work rather than
returning a wrong answer, so the tests lean on the failure paths: ambiguous
anchors, stale anchors, half-written batches, and edits that break the file
they touch.
"""

from __future__ import annotations

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.core.rollback import RollbackJournal
from glaze.editing import (
    AnchorError,
    ChangeSet,
    ChangeSetError,
    Edit,
    EditError,
    EditKind,
    apply_edit,
    diff_stats,
    resolve,
    unified_diff,
)
from glaze.skills.builtin.edit import SKILL
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext

SOURCE = """\
def greet(name):
    message = "hello " + name
    return message


def farewell(name):
    message = "bye " + name
    return message
"""


async def tools():
    await SKILL.setup(SkillContext())
    return {tool.name: tool for tool in SKILL.build_tools()}


# --------------------------------------------------------------------------- #
# Anchor resolution
# --------------------------------------------------------------------------- #
class TestResolve:
    def test_exact_match(self):
        match = resolve(SOURCE, 'return message\n\n\ndef farewell')
        assert match.exact
        assert match.confidence == 1.0

    def test_a_repeated_anchor_is_refused(self):
        with pytest.raises(AnchorError, match="appears 2 times"):
            resolve(SOURCE, "    return message")

    def test_occurrence_disambiguates(self):
        first = resolve(SOURCE, "    return message", occurrence=1)
        second = resolve(SOURCE, "    return message", occurrence=2)
        assert first.start < second.start

    def test_occurrence_out_of_range_says_how_many_there_are(self):
        with pytest.raises(AnchorError, match="only 2"):
            resolve(SOURCE, "    return message", occurrence=5)

    def test_whitespace_differences_still_match(self):
        # The model repeats the line with different indentation than the file.
        match = resolve(SOURCE, 'message  =  "hello " + name')
        assert match.strategy == "whitespace"

    def test_fuzzy_match_reports_confidence(self):
        match = resolve(SOURCE, 'def greet(nome):\n    message = "hello " + nome')
        assert match.strategy == "fuzzy"
        assert 0.85 <= match.confidence < 1.0

    def test_a_genuinely_absent_anchor_says_to_re_read(self):
        with pytest.raises(AnchorError, match="Read the file again"):
            resolve(SOURCE, "def something_that_is_not_there(x, y, z):")

    def test_an_empty_anchor_is_rejected(self):
        with pytest.raises(AnchorError, match="empty anchor"):
            resolve(SOURCE, "")

    def test_ambiguous_fuzzy_matches_ask_for_more_context(self):
        text = "def a():\n    do_the_thing(1)\n\ndef b():\n    do_the_thing(2)\n"
        with pytest.raises(AnchorError, match="more surrounding context"):
            resolve(text, "    do_the_thingg(9)")


# --------------------------------------------------------------------------- #
# Edit application
# --------------------------------------------------------------------------- #
class TestApplyEdit:
    def test_replace(self):
        edit = Edit(path="x.py", anchor='"hello "', content='"hi "')
        assert '"hi " + name' in apply_edit(SOURCE, edit)

    def test_replace_records_how_it_matched(self):
        edit = Edit(path="x.py", anchor='"hello "', content='"hi "')
        apply_edit(SOURCE, edit)
        assert edit.match is not None
        assert edit.match.strategy == "exact"

    def test_delete_does_not_leave_a_blank_line(self):
        edit = Edit(path="x.py", kind=EditKind.DELETE, anchor='    message = "hello " + name\n')
        result = apply_edit(SOURCE, edit)
        assert "hello" not in result
        assert "\n\n    return message" not in result

    def test_insert_after_reindents_to_the_anchor(self):
        edit = Edit(
            path="x.py",
            kind=EditKind.INSERT_AFTER,
            anchor='    message = "hello " + name',
            content="assert name",
        )
        result = apply_edit(SOURCE, edit)
        assert "    assert name" in result

    def test_insert_before(self):
        edit = Edit(
            path="x.py",
            kind=EditKind.INSERT_BEFORE,
            anchor="def greet(name):",
            content="# a greeting",
        )
        result = apply_edit(SOURCE, edit)
        assert result.startswith("# a greeting\ndef greet")

    def test_insert_preserves_internal_indentation(self):
        edit = Edit(
            path="x.py",
            kind=EditKind.INSERT_AFTER,
            anchor='    message = "hello " + name',
            content="if not name:\n    raise ValueError",
        )
        result = apply_edit(SOURCE, edit)
        assert "    if not name:" in result
        assert "        raise ValueError" in result

    def test_insert_after_the_last_statement_stays_in_the_block(self):
        """The next line dedents; the insertion must not follow it out."""
        text = "def f():\n    a = 1\n    b = 2\n\ndef g():\n    pass\n"
        edit = Edit(
            path="x.py",
            kind=EditKind.INSERT_AFTER,
            anchor="    b = 2",
            content="return a + b",
        )
        assert "    return a + b" in apply_edit(text, edit)

    def test_insert_after_a_block_opener_indents_into_the_body(self):
        text = "def f():\n    a = 1\n"
        edit = Edit(
            path="x.py", kind=EditKind.INSERT_AFTER, anchor="def f():", content="'''doc'''"
        )
        assert "    '''doc'''" in apply_edit(text, edit)

    def test_create_replaces_everything(self):
        edit = Edit(path="x.py", kind=EditKind.CREATE, content="new content\n")
        assert apply_edit("", edit) == "new content\n"

    def test_append_adds_a_newline_when_needed(self):
        edit = Edit(path="x.py", kind=EditKind.APPEND, content="tail")
        assert apply_edit("head", edit) == "head\ntail"
        assert apply_edit("head\n", edit) == "head\ntail"

    def test_append_to_an_empty_file(self):
        edit = Edit(path="x.py", kind=EditKind.APPEND, content="only")
        assert apply_edit("", edit) == "only"

    def test_an_edit_without_a_path_is_rejected(self):
        with pytest.raises(EditError, match="needs a path"):
            Edit(path="", anchor="a", content="b").validate()

    def test_replace_without_an_anchor_says_what_to_pass(self):
        with pytest.raises(EditError, match="a snippet you have actually read"):
            Edit(path="x.py", anchor="   ", content="b").validate()

    def test_occurrence_is_one_based(self):
        with pytest.raises(EditError, match="1-based"):
            Edit(path="x.py", anchor="a", content="b", occurrence=0).validate()

    def test_round_trips_through_a_dict(self):
        edit = Edit.from_dict(
            {"path": "x.py", "kind": "insert_after", "anchor": "a", "content": "b"}
        )
        assert edit.kind is EditKind.INSERT_AFTER


class TestDiffHelpers:
    def test_unified_diff_names_both_sides(self):
        diff = unified_diff("x.py", "a\n", "b\n")
        assert "a/x.py" in diff and "b/x.py" in diff

    def test_diff_stats(self):
        assert diff_stats("a\nb\n", "a\nc\nd\n") == {"added": 2, "removed": 1}

    def test_identical_text_has_no_diff(self):
        assert unified_diff("x.py", "same\n", "same\n") == ""


# --------------------------------------------------------------------------- #
# Change sets
# --------------------------------------------------------------------------- #
@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "mod.py").write_text(SOURCE)
    (tmp_path / "other.py").write_text("VALUE = 1\n")
    return tmp_path


@pytest.fixture
def journal(tmp_path):
    return RollbackJournal(tmp_path / ".undo")


class TestChangeSetPreview:
    async def test_preview_writes_nothing(self, workspace):
        changeset = ChangeSet("t", workspace=workspace)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hi "'))
        preview = await changeset.preview()
        assert preview.ok
        assert (workspace / "mod.py").read_text() == SOURCE

    async def test_preview_reports_the_diff(self, workspace):
        changeset = ChangeSet("t", workspace=workspace)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hi "'))
        preview = await changeset.preview()
        assert '-    message = "hello " + name' in preview.render()
        assert preview.stats() == {"files": 1, "added": 1, "removed": 1}

    async def test_every_problem_is_reported_not_just_the_first(self, workspace):
        changeset = ChangeSet("t", workspace=workspace)
        changeset.add(Edit(path="mod.py", anchor="absolutely not present here", content="x"))
        changeset.add(Edit(path="missing.py", anchor="a", content="b"))
        preview = await changeset.preview()
        assert len(preview.problems) == 2

    async def test_an_empty_change_set_is_a_problem(self, workspace):
        preview = await ChangeSet("t", workspace=workspace).preview()
        assert not preview.ok

    async def test_creating_over_an_existing_file_is_refused(self, workspace):
        changeset = ChangeSet("t", workspace=workspace)
        changeset.add(Edit(path="mod.py", kind=EditKind.CREATE, content="x"))
        preview = await changeset.preview()
        assert any("already exists" in problem for problem in preview.problems)

    async def test_sequential_edits_see_each_other(self, workspace):
        """The second anchor only exists because the first edit created it."""
        changeset = ChangeSet("t", workspace=workspace)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"salve "'))
        changeset.add(Edit(path="mod.py", anchor='"salve "', content='"ciao "'))
        preview = await changeset.preview()
        assert preview.ok
        assert '"ciao "' in preview.changes[0].after


class TestChangeSetApply:
    async def test_apply_writes_the_file(self, workspace, journal):
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hi "'))
        await changeset.apply()
        assert '"hi "' in (workspace / "mod.py").read_text()

    async def test_a_failing_edit_writes_nothing_at_all(self, workspace, journal):
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hi "'))
        changeset.add(Edit(path="other.py", anchor="NOT THERE", content="x"))
        with pytest.raises(ChangeSetError, match="nothing was written"):
            await changeset.apply()
        assert (workspace / "mod.py").read_text() == SOURCE

    async def test_the_whole_set_reverts_from_one_checkpoint(self, workspace, journal):
        changeset = ChangeSet("rename", workspace=workspace, journal=journal)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hi "'))
        changeset.add(Edit(path="other.py", anchor="VALUE = 1", content="VALUE = 2"))
        applied = await changeset.apply()

        assert (workspace / "other.py").read_text() == "VALUE = 2\n"
        await journal.rollback_to(applied.checkpoint)
        assert (workspace / "mod.py").read_text() == SOURCE
        assert (workspace / "other.py").read_text() == "VALUE = 1\n"

    async def test_an_edit_that_breaks_the_syntax_is_rolled_back(self, workspace, journal):
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="mod.py", anchor="def greet(name):", content="def greet(:"))
        with pytest.raises(ChangeSetError, match="broke a file and was rolled back"):
            await changeset.apply()
        assert (workspace / "mod.py").read_text() == SOURCE

    async def test_verification_can_be_switched_off(self, workspace, journal):
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="mod.py", anchor="def greet(name):", content="def greet(:"))
        await changeset.apply(verify=False)
        assert "def greet(:" in (workspace / "mod.py").read_text()

    async def test_an_already_broken_file_is_not_blamed_on_this_edit(self, workspace, journal):
        broken = workspace / "broken.py"
        broken.write_text("def f(:\n    pass\n")
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="broken.py", anchor="    pass", content="    return 1"))
        await changeset.apply()  # must not raise
        assert "return 1" in broken.read_text()

    async def test_non_python_files_are_not_syntax_checked(self, workspace, journal):
        (workspace / "notes.md").write_text("# title\n")
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="notes.md", anchor="# title", content="((("))
        await changeset.apply()
        assert "(((" in (workspace / "notes.md").read_text()

    async def test_a_no_op_change_set_is_an_error(self, workspace, journal):
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hello "'))
        with pytest.raises(ChangeSetError, match="produced no change"):
            await changeset.apply()

    async def test_create_makes_parent_directories(self, workspace, journal):
        changeset = ChangeSet("t", workspace=workspace, journal=journal)
        changeset.add(
            Edit(path="deep/nested/new.py", kind=EditKind.CREATE, content="X = 1\n")
        )
        await changeset.apply()
        assert (workspace / "deep/nested/new.py").read_text() == "X = 1\n"

    async def test_applying_without_a_journal_still_works(self, workspace):
        changeset = ChangeSet("t", workspace=workspace)
        changeset.add(Edit(path="mod.py", anchor='"hello "', content='"hi "'))
        applied = await changeset.apply()
        assert applied.changes


# --------------------------------------------------------------------------- #
# The edit skill
# --------------------------------------------------------------------------- #
class TestEditSkill:
    async def test_replace(self, workspace, journal):
        registry = await tools()
        tool = registry["replace"]
        ctx = ToolContext(workspace=workspace, journal=journal)
        result = await tool.execute(
            tool.Args(path="mod.py", find='"hello "', replace='"hi "'), ctx
        )
        assert '"hi "' in (workspace / "mod.py").read_text()
        assert "edit.revert" in result["summary"]

    async def test_an_ambiguous_anchor_tells_the_model_what_to_do(self, workspace, journal):
        registry = await tools()
        tool = registry["replace"]
        with pytest.raises(ToolExecutionError, match="Add surrounding lines"):
            await tool.execute(
                tool.Args(path="mod.py", find="    return message", replace="    return None"),
                ToolContext(workspace=workspace, journal=journal),
            )

    async def test_insert(self, workspace, journal):
        registry = await tools()
        tool = registry["insert"]
        await tool.execute(
            tool.Args(
                path="mod.py",
                anchor="def greet(name):",
                content='"""Greet someone."""',
                position="after",
            ),
            ToolContext(workspace=workspace, journal=journal),
        )
        assert '    """Greet someone."""' in (workspace / "mod.py").read_text()

    async def test_create_and_then_refuse_to_recreate(self, workspace, journal):
        registry = await tools()
        tool = registry["create"]
        ctx = ToolContext(workspace=workspace, journal=journal)
        await tool.execute(tool.Args(path="fresh.py", content="A = 1\n"), ctx)
        assert (workspace / "fresh.py").read_text() == "A = 1\n"
        with pytest.raises(ToolExecutionError, match="already exists"):
            await tool.execute(tool.Args(path="fresh.py", content="A = 2\n"), ctx)

    async def test_preview_does_not_write(self, workspace, journal):
        registry = await tools()
        tool = registry["preview"]
        result = await tool.execute(
            tool.args_model(
                label="try it",
                edits=[{"path": "mod.py", "kind": "replace", "anchor": '"hello "', "content": '"hi "'}],
            ),
            ToolContext(workspace=workspace, journal=journal),
        )
        assert result["ok"]
        assert (workspace / "mod.py").read_text() == SOURCE

    async def test_preview_needs_read_permission_only(self):
        from glaze.core.types import Permission

        registry = await tools()
        assert registry["preview"].permissions == frozenset({Permission.FILESYSTEM_READ})

    async def test_apply_is_atomic_across_files(self, workspace, journal):
        registry = await tools()
        tool = registry["apply"]
        with pytest.raises(ToolExecutionError, match="nothing was written"):
            await tool.execute(
                tool.args_model(
                    label="two files",
                    edits=[
                        {"path": "mod.py", "kind": "replace", "anchor": '"hello "', "content": '"hi "'},
                        {"path": "other.py", "kind": "replace", "anchor": "MISSING", "content": "x"},
                    ],
                ),
                ToolContext(workspace=workspace, journal=journal),
            )
        assert (workspace / "mod.py").read_text() == SOURCE

    async def test_a_malformed_edit_names_its_index(self, workspace, journal):
        registry = await tools()
        tool = registry["apply"]
        with pytest.raises(ToolExecutionError, match="edit 2"):
            await tool.execute(
                tool.args_model(
                    label="x",
                    edits=[
                        {"path": "mod.py", "kind": "replace", "anchor": "a", "content": "b"},
                        {"path": "", "kind": "replace", "anchor": "a", "content": "b"},
                    ],
                ),
                ToolContext(workspace=workspace, journal=journal),
            )

    async def test_rename_symbol_previews_by_default(self, workspace, journal):
        registry = await tools()
        tool = registry["rename_symbol"]
        result = await tool.execute(
            tool.Args(old="greet", new="salute", directory="."),
            ToolContext(workspace=workspace, journal=journal),
        )
        assert result["occurrences"] == 1
        assert "Nothing written" in result["summary"]
        assert "greet" in (workspace / "mod.py").read_text()

    async def test_rename_symbol_applies_when_asked(self, workspace, journal):
        registry = await tools()
        tool = registry["rename_symbol"]
        await tool.execute(
            tool.Args(old="message", new="text", directory=".", preview_only=False),
            ToolContext(workspace=workspace, journal=journal),
        )
        content = (workspace / "mod.py").read_text()
        assert "text" in content and "message" not in content

    async def test_rename_matches_whole_words_only(self, workspace, journal):
        (workspace / "words.py").write_text("value = 1\nvalues = 2\nmy_value = 3\n")
        registry = await tools()
        tool = registry["rename_symbol"]
        await tool.execute(
            tool.Args(old="value", new="amount", directory=".", preview_only=False),
            ToolContext(workspace=workspace, journal=journal),
        )
        content = (workspace / "words.py").read_text()
        assert "amount = 1" in content
        assert "values = 2" in content      # not a whole-word match
        assert "my_value = 3" in content    # nor is this

    async def test_renaming_something_absent_says_so(self, workspace, journal):
        registry = await tools()
        tool = registry["rename_symbol"]
        with pytest.raises(ToolExecutionError, match="does not appear"):
            await tool.execute(
                tool.Args(old="nonexistent_symbol", new="x", directory="."),
                ToolContext(workspace=workspace, journal=journal),
            )

    async def test_renaming_a_non_identifier_is_refused(self, workspace, journal):
        registry = await tools()
        tool = registry["rename_symbol"]
        with pytest.raises(ToolExecutionError, match="not an identifier"):
            await tool.execute(
                tool.Args(old="a + b", new="c", directory="."),
                ToolContext(workspace=workspace, journal=journal),
            )

    async def test_revert_restores_every_file_in_the_set(self, workspace, journal):
        registry = await tools()
        ctx = ToolContext(workspace=workspace, journal=journal)
        await registry["apply"].execute(
            registry["apply"].args_model(
                label="two edits",
                edits=[
                    {"path": "mod.py", "kind": "replace", "anchor": '"hello "', "content": '"hi "'},
                    {"path": "other.py", "kind": "replace", "anchor": "VALUE = 1", "content": "VALUE = 9"},
                ],
            ),
            ctx,
        )
        message = await registry["revert"].execute(registry["revert"].Args(), ctx)
        assert "2 file(s) restored" in message
        assert (workspace / "mod.py").read_text() == SOURCE
        assert (workspace / "other.py").read_text() == "VALUE = 1\n"

    async def test_revert_without_a_journal_explains(self, workspace):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match=r"agent\.rollback"):
            await registry["revert"].execute(
                registry["revert"].Args(), ToolContext(workspace=workspace)
            )

    async def test_history_lists_applied_sets(self, workspace, journal):
        registry = await tools()
        ctx = ToolContext(workspace=workspace, journal=journal)
        await registry["replace"].execute(
            registry["replace"].Args(path="mod.py", find='"hello "', replace='"hi "'), ctx
        )
        result = await registry["history"].execute(registry["history"].args_model(), ctx)
        assert result["count"] >= 1

    async def test_edited_files_are_recorded_as_artifacts(self, workspace, journal):
        from glaze.agent.working_memory import WorkingMemory

        working = WorkingMemory()
        registry = await tools()
        await registry["replace"].execute(
            registry["replace"].Args(path="mod.py", find='"hello "', replace='"hi "'),
            ToolContext(workspace=workspace, journal=journal, working=working),
        )
        assert any(artifact.path.endswith("mod.py") for artifact in working.artifacts)


class TestEditContract:
    async def test_writing_tools_are_serial(self):
        for name, tool in (await tools()).items():
            if name in {"preview", "history"}:
                continue
            assert not tool.parallel_safe, name

    async def test_destructive_tools_are_high_risk(self):
        registry = await tools()
        for name in ("delete", "apply", "rename_symbol", "revert"):
            assert registry[name].risk.name == "HIGH", name

    async def test_schemas_are_model_ready(self):
        for tool in (await tools()).values():
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters
            assert len(tool.description) > 20
