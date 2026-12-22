from pathlib import Path

import pytest
from pydantic import SecretStr

from saga.cli import repair_settings
from saga.config.settings import Services
from saga.content import ContentManager
from saga.library import manuscript, open_library
from saga.story import Project, Publication, checksum

from .conftest import create_book
from .examples import FIRST, PLAN, REVIEW
from .test_cli import invoke

SOURCE = {
    "SAGA_MODEL": "writer",
    "SAGA_NEO4J_URI": "bolt://127.0.0.1:1",
    "SAGA_NEO4J_PASSWORD": "source-password",
}


def accepted_book(
    tmp_path: Path,
    project: Project,
    second: str,
    *,
    first: str = FIRST,
    names: list[str] | None = None,
) -> ContentManager:
    original = Services(model="writer", neo4j_uri=SOURCE["SAGA_NEO4J_URI"])
    project = project.model_copy(update={"services": original.binding})
    files = create_book(tmp_path, project)
    with files.lock(), open_library(files, writable=True) as library:
        chapter = Publication(
            project=project.digest,
            number=1,
            previous=None,
            plan=files.put(PLAN),
            scenes=[files.put(first), files.put(second)],
            mentions=[names if names is not None else ["Ada", "Ben"], []],
            viewpoints=["Ada", "Ben"],
            scene_embeddings=[],
            revision=0,
            manuscript=checksum(manuscript(project.book, 1, [first, second])),
            review=REVIEW,
        )
        library.stage(chapter)
        library.accept(chapter)
    return files


def test_repair_scan_is_offline_and_read_only(tmp_path: Path, project: Project) -> None:
    files = accepted_book(tmp_path, project, "AdaはBenと会った。")
    before = {p: p.read_bytes() for p in files.root.rglob("*") if p.is_file()}
    Path("saga.env").write_text("SAGA_UNKNOWN=private\n")
    assert "repair --check" in invoke("status", "-p", "book").stdout
    scan = invoke("repair", "-p", "book", "--check")
    assert scan.returncode == 0 and scan.stderr == ""
    assert scan.stdout.splitlines() == [
        "Accepted chapters: 1 · Scenes: 2",
        "Missing name links: 2",
        "Affected chapters: 1",
    ]
    assert before == {p: p.read_bytes() for p in files.root.rglob("*") if p.is_file()}
    assert not Path("book-repaired").exists()


def test_force_bypasses_detection_only(tmp_path: Path, project: Project) -> None:
    accepted_book(tmp_path, project, "Dawn.")
    assert "repair --check" not in invoke("status", "-p", "book").stdout
    for mode in ("--mentions-only", "--full"):
        result = invoke("repair", "-p", "book", mode)
        assert result.returncode == 0 and "No repair needed" in result.stdout
        forced = invoke("repair", "-p", "book", mode, "--force", **SOURCE)
        assert forced.returncode == 1 and "--destination-env" in forced.stderr
    assert not Path("book-repaired").exists()


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--check", "--force"],
        ["--check", "--to", "copy"],
        ["--mentions-only", "--full"],
        ["--full", "--database", "copy", "--destination-env", "other.env"],
    ],
)
def test_repair_rejects_conflicting_options(flags: list[str]) -> None:
    assert invoke("repair", "-p", "book", *flags).returncode == 2


def test_repair_graph_options_keep_model_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    original = Services(
        model="writer",
        neo4j_uri="bolt://localhost:1234",
        neo4j_user="source",
        neo4j_database="original",
        neo4j_password=SecretStr("source-password"),
        api_key=SecretStr("writer-key"),
    )
    assert repair_settings(original, "copy", None) == original.model_copy(
        update={"neo4j_database": "copy"}
    )
    path = Path("copy.env")
    monkeypatch.setenv("SAGA_NEO4J_USER", "ambient")
    monkeypatch.setenv("SAGA_NEO4J_PASSWORD", "ambient-password")
    graph = "SAGA_NEO4J_URI=bolt://localhost:5678\n"
    path.write_text(graph)
    with pytest.raises(ValueError, match="URI and password"):
        repair_settings(original, None, path)
    graph += "SAGA_NEO4J_PASSWORD=copy-password\n"
    path.write_text(graph + "SAGA_TEXT_URL=http://localhost:9000\n")
    with pytest.raises(ValueError, match="only SAGA_NEO4J_"):
        repair_settings(original, None, path)
    path.write_text(graph)
    destination = repair_settings(original, None, path)
    assert destination == Services(
        model="writer",
        api_key=SecretStr("writer-key"),
        neo4j_uri="bolt://localhost:5678",
        neo4j_password=SecretStr("copy-password"),
    )


def test_cli_repairs_into_a_dedicated_database(
    tmp_path: Path, project: Project, pytestconfig: pytest.Config
) -> None:
    from saga.desktop.managed import ManagedGraph
    from saga.desktop.profiles import Shelf

    runtime: Path | None = pytestconfig.getoption("--managed-runtime")
    if not runtime:
        pytest.skip("Needs --managed-runtime for a private Neo4j store")
    files = accepted_book(tmp_path, project, "AdaはBenと会った。")
    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    profile = shelf.bind(shelf.new_path(), Services(model="writer"))
    server = ManagedGraph(shelf, runtime)
    config = tmp_path / "copy.env"
    config.write_text(
        f"SAGA_NEO4J_URI={profile.services.neo4j_uri}\n"
        f"SAGA_NEO4J_PASSWORD={profile.services.neo4j_password.get_secret_value()}\n"
    )
    try:
        server.open(profile, create=True)
        result = invoke(
            "repair", "-p", "book", "--mentions-only", "--destination-env", str(config), **SOURCE
        )
        assert result.returncode == 0, result.stderr
        assert "Repaired book saved" in result.stdout
    finally:
        server.close()
    copy = ContentManager(tmp_path / "book-repaired")
    with open_library(files) as original, open_library(copy) as repaired:
        assert original.accepted[0].mentions[1] == []
        assert repaired.accepted[0].mentions[1] == ["Ada", "Ben"]
        assert original.accepted[0].manuscript == repaired.accepted[0].manuscript
        assert repaired.project.services == profile.services.binding
        assert original.project.identity != repaired.project.identity


def test_force_does_not_override_active_work_or_corrupted_manuscripts(
    tmp_path: Path, project: Project
) -> None:
    files = accepted_book(tmp_path, project, "Dawn.")
    options = ("repair", "-p", "book", "--mentions-only", "--force", "--database", "copy")
    with files.lock(), open_library(files, writable=True) as library:
        library.database.execute("CREATE TABLE checkpoints(thread_id TEXT)")
        library.database.execute("INSERT INTO checkpoints VALUES (?)", (f"{project.identity}/2",))
        library.database.commit()
    assert "interrupted chapter" in invoke(*options, **SOURCE).stderr
    with files.lock(), open_library(files, writable=True) as library:
        library.save_preview("b" * 64)
    assert "held draft" in invoke(*options, **SOURCE).stderr
    files.path("chapters/001.md").write_bytes(b"Edited externally")
    assert "checksum mismatch" in invoke(*options, **SOURCE).stderr
    assert not Path(".book-repaired.repair").exists()


def test_full_repair_needed_if_longer_name_invalidates_an_old_fact(
    tmp_path: Path, project: Project
) -> None:
    from saga.repair import check
    from saga.story import Book

    data = project.book.model_dump()
    data["outline"]["entities"].append(dict(name="Ben Lee", kind="character", description="Pilot"))
    files = accepted_book(
        tmp_path,
        project.model_copy(update={"book": Book.model_validate(data)}),
        "Dawn.",
        first="Ben Lee holds out a coin to Ada.",
        names=["Ada", "Ben", "Ben Lee"],
    )
    report = check(files)
    assert report.needs_facts == 1 and report.affected == (1,) and not report.missing
    result = invoke(
        "repair", "-p", "book", "--mentions-only", "--force", "--database", "copy", **SOURCE
    )
    assert result.returncode == 1 and "Use full repair" in result.stderr
    assert not Path(".book-repaired.repair").exists()


def test_force_refuses_original_database_and_nested_or_existing_paths(
    tmp_path: Path, project: Project
) -> None:
    files = accepted_book(tmp_path, project, "AdaはBenと会った。")
    options = ("repair", "-p", "book", "--full", "--force", "--database", "neo4j")
    assert "separate empty Neo4j" in invoke(*options, **SOURCE).stderr
    Path("taken").mkdir()
    for name, reason in [
        ("book/sub", "outside the original"),
        (".book.repair", "reserved"),
        ("taken", "new destination"),
    ]:
        assert reason in invoke(*options, "--to", name, **SOURCE).stderr
    assert not (files.root / "sub").exists()
    assert not Path(".book-repaired.repair").exists()
