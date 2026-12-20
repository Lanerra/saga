import subprocess
import sys
from io import StringIO
from pathlib import Path

import httpx
import pytest

from saga.__main__ import arguments
from saga.cli import bootstrap
from saga.config.settings import Settings
from saga.content import ContentManager, decode
from saga.model import Model
from saga.story import Book

from .examples import FINDINGS, FIRST, PLAN, REVIEW, SECOND, Responses, StoryGraph


def invoke(*arguments: str, **settings: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "saga", *arguments],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
        env={
            "HOME": str(Path.cwd()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(Path(__file__).parents[1]),
            **settings,
        },
    )


def test_help_and_selection_are_service_free() -> None:
    Path("saga.env").write_text("SAGA_UNKNOWN=private\n")
    help_result = invoke("--help")
    assert help_result.returncode == 0 and help_result.stderr == ""
    assert "Semantic And Graph-enhanced Authoring" in help_result.stdout
    missing = invoke("generate")
    assert missing.returncode == 2 and "--project-dir" in missing.stderr
    assert list(Path.cwd().iterdir()) == [Path.cwd() / "saga.env"]


async def test_bootstrap_from_stdin_only_proposes_a_plan(
    planned_book: Book, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    book = planned_book
    command = "saga bootstrap -p ferry --chapters 2 --scenes 2 --words 403 --strict -"
    monkeypatch.setattr(sys, "argv", command.split())
    monkeypatch.setattr(sys, "stdin", StringIO(book.premise))
    options = arguments()
    files = ContentManager(options.project_dir)
    replies = Responses(book.outline)
    async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
        await bootstrap(files, options, Model(Settings(model="writer"), client))
    assert decode(Book, files.read("book.json")) == book.model_copy(update={"quality": "strict"})
    assert list(files.root.iterdir()) == [files.root / "book.json"]
    assert len(replies.prompts) == 1 and book.premise in replies.prompts[0]
    output = capsys.readouterr()
    assert "book.json" in output.out and book.premise not in output.out and output.err == ""


def test_missing_and_legacy_projects_are_untouched() -> None:
    assert invoke("status", "-p", "unknown").returncode == 1
    assert not Path("unknown").exists()
    directory = Path("old")
    directory.mkdir()
    legacy = directory / "config.json"
    legacy.write_bytes(b"old story")
    result = invoke("export", "-p", "old")
    assert result.returncode == 1 and "saga.sqlite" in result.stderr
    assert list(directory.iterdir()) == [legacy] and legacy.read_bytes() == b"old story"


def test_changed_service_settings_stop_before_any_connection(files: ContentManager) -> None:
    before = files.read("saga.sqlite")
    result = invoke(
        "generate",
        "-p",
        str(files.root),
        SAGA_MODEL="another-writer",
        SAGA_NEO4J_URI="bolt://127.0.0.1:1",
        SAGA_NEO4J_PASSWORD="private-token",
    )
    assert result.returncode == 1 and "approved models and database settings" in result.stderr
    assert "private-token" not in result.stderr and files.read("saga.sqlite") == before


def test_candidate_is_explicit_and_invalid_input_precedes_requests(book: Book) -> None:
    directory = Path("future")
    directory.mkdir()
    candidate = directory / "book.json"
    candidate.write_text(book.model_dump_json())
    assert "Unapproved candidate" in invoke("status", "-p", "future").stdout
    status = invoke(
        "generate",
        "-p",
        "future",
        SAGA_MODEL="demo",
        SAGA_NEO4J_URI="bolt://127.0.0.1:1",
        SAGA_NEO4J_PASSWORD="test-only",
    )
    assert status.returncode == 1 and "--from-candidate" in status.stderr
    assert list(directory.iterdir()) == [candidate]
    collision = invoke("bootstrap", "-p", "future", "Test.", SAGA_MODEL="demo")
    assert collision.returncode == 1 and "new project" in collision.stderr
    assert candidate.read_text() == book.model_dump_json()
    invalid = invoke("bootstrap", "-p", "invalid", "--chapters", "0", "Test.", SAGA_MODEL="demo")
    assert invalid.returncode == 1 and not Path("invalid").exists()


async def test_export_and_status_reopen_in_new_process_without_settings(
    files: ContentManager,
) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW, PLAN, "Ben and Ada row.", "Dawn.", REVIEW).write(
        files, graph, limit=2
    )
    Path("saga.env").write_text("SAGA_UNKNOWN=private\n")
    report = invoke("status", "-p", str(files.root))
    assert report.returncode == 0 and "Accepted 2/2 chapters" in report.stdout
    assert (
        REVIEW.summary and "19/403 words" in report.stdout and REVIEW.summary not in report.stdout
    )
    result = invoke("export", "-p", str(files.root))
    assert result.returncode == 0 and "novel_full.md" in result.stdout
    assert files.read("exports/novel_full.md").startswith(b"# The Fare\n\n## 1. Arrival")


async def test_review_notes_are_explicit_and_available_offline(files: ContentManager) -> None:
    await Responses(PLAN, FIRST, SECOND, FINDINGS, FIRST, FINDINGS).write(files, StoryGraph())
    report = invoke("status", "-p", str(files.root))
    assert "--chapter 1" in report.stdout and FINDINGS.issues[0].repair not in report.stdout
    notes = invoke("status", "-p", str(files.root), "--chapter", "1")
    assert notes.returncode == 0 and "1. Arrival" in notes.stdout
    assert (
        FINDINGS.summary
        and FINDINGS.summary in notes.stdout
        and FINDINGS.issues[0].repair in notes.stdout
    )
    assert "Scene 2 — Ada declined." in notes.stdout and FIRST not in notes.stdout
    assert "Scene 1 · Ben → Ada — Ben offered the fare." in notes.stdout
    missing = invoke("status", "-p", str(files.root), "--chapter", "2")
    assert missing.returncode == 1 and "accepted chapter" in missing.stderr


@pytest.mark.parametrize(
    "command", ["bootstrap", "generate", "quick", "export", "status", "accept", "revise", "branch"]
)
def test_help_for_each_command(command: str) -> None:
    result = invoke(command, "--help")
    assert result.returncode == 0 and "--project-dir" in result.stdout


def test_redraft_takes_its_own_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    command = "saga revise -p ferry --scene 2 --redraft".split()
    monkeypatch.setattr(sys, "argv", [*command, "Start fresh."])
    options = arguments()
    assert options.redraft == "Start fresh." and options.instructions is None
    monkeypatch.setattr(sys, "argv", [*command, "Start fresh.", "--replace", "old", "new"])
    with pytest.raises(SystemExit) as error:
        arguments()
    assert error.value.code == 2


async def test_invalid_catalog_leaves_only_an_unapproved_editable_candidate(
    monkeypatch: pytest.MonkeyPatch, planned_book: Book, capsys: pytest.CaptureFixture[str]
) -> None:
    from pydantic import ValidationError

    command = "saga bootstrap -p ferry --chapters 2 --scenes 2 --words 403 -"
    monkeypatch.setattr(sys, "argv", command.split())
    monkeypatch.setattr(sys, "stdin", StringIO(planned_book.premise))
    options = arguments()
    duplicate = planned_book.outline.model_copy(deep=True)
    duplicate.entities.append(duplicate.entities[0])
    files = ContentManager(options.project_dir)
    replies = Responses(duplicate)
    async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
        with pytest.raises(ValidationError, match="distinct name"):
            await bootstrap(files, options, Model(Settings(model="writer"), client))
    assert list(files.root.iterdir()) == [files.root / "book.json"]
    assert len(replies.prompts) == 1
    captured = capsys.readouterr().out
    assert "book.json" in captured and planned_book.premise not in captured
    assert invoke("status", "-p", "ferry").returncode == 1
    refused = invoke(
        "generate",
        "-p",
        "ferry",
        "--from-candidate",
        SAGA_MODEL="writer",
        SAGA_NEO4J_PASSWORD="private",
        SAGA_NEO4J_URI="bolt://127.0.0.1:1",
    )
    assert refused.returncode == 1 and "distinct name" in refused.stderr
    assert not files.path("saga.sqlite").exists()
    import json

    candidate = json.loads(files.read("book.json"))
    assert candidate["outline"]["entities"].pop() == candidate["outline"]["entities"][0]
    assert Book.model_validate(candidate) == planned_book
    files.path("book.json").write_text(json.dumps(candidate))
    assert invoke("status", "-p", "ferry").stdout == "Unapproved candidate with 2 chapters\n"
