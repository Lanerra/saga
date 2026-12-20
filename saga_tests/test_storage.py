import os
from pathlib import Path

import pytest

from saga import content
from saga.content import ContentManager
from saga.library import DATABASE, approve, open_library
from saga.story import Project


def break_publication(patch: pytest.MonkeyPatch, failure: object) -> None:
    """Fail the step that gives a finished file its name on this platform."""
    if hasattr(os, "O_TMPFILE"):
        patch.setattr(os, "link", failure)
    else:
        patch.setattr(content, "_rename_exclusive", failure)


def test_project_creation_and_approval_are_exclusive(
    files: ContentManager, project: Project
) -> None:
    original = files.read(DATABASE)
    with pytest.raises(FileExistsError):
        files.create()
    with files.lock():
        with pytest.raises(BlockingIOError), files.lock():
            pytest.fail("A second writer acquired the same project")
        with pytest.raises(FileExistsError, match="already approved"):
            approve(files, project)
    assert files.read(DATABASE) == original
    assert files.root.stat().st_mode & 0o077 == 0


def test_selected_directory_can_be_relative_but_cannot_alias_another_project(
    files: ContentManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    working = tmp_path / "workspace"
    working.mkdir()
    monkeypatch.chdir(working)
    selected = ContentManager(Path("../book"))
    assert selected.root == files.root
    assert selected.read("book.json") == files.read("book.json")
    with pytest.raises(ValueError, match="relative"):
        selected.write("../outside", b"test")
    (working / "other").symlink_to(files.root, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        ContentManager(Path("other"))


def test_project_cannot_be_reapproved_after_database_loss(
    files: ContentManager, project: Project
) -> None:
    files.path(DATABASE).rename(files.root / "original")
    with pytest.raises(ValueError, match="Restore the original"):
        approve(files, project)
    assert not files.path(DATABASE).exists()


@pytest.mark.parametrize("operation", ["link", "mkdir"])
def test_approval_interruption_leaves_a_candidate_or_a_complete_approval(
    tmp_path: Path, project: Project, operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = ContentManager(tmp_path / "new")
    candidate.create()
    original = project.book.model_dump_json().encode()
    candidate.write("book.json", original)

    def interrupted(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    with candidate.lock():
        with monkeypatch.context() as patch:
            if operation == "link":
                break_publication(patch, interrupted)
            else:
                patch.setattr(os, operation, interrupted)
            with pytest.raises(OSError, match="disk full"):
                approve(candidate, project)
        assert candidate.read("book.json") == original
        assert not (candidate.root / "work").exists()
        if operation == "link":
            assert not candidate.path(DATABASE).exists()
            approve(candidate, project)
        with open_library(candidate) as library:
            assert library.project == project and not library.accepted and library.pending is None
        assert candidate.text(candidate.put("First scene")) == "First scene"


def test_approval_integrity_is_checked_before_work(files: ContentManager) -> None:
    with open_library(files, writable=True) as library, library.database as database:
        database.execute("UPDATE project SET digest = ?", ("b" * 64,))
    with pytest.raises(ValueError, match="Approval checksum"), open_library(files):
        pytest.fail("A corrupted project identity cannot be used")


def test_changed_approved_plan_fails_closed(files: ContentManager) -> None:
    plan = files.path("book.json")
    plan.write_text(plan.read_text().replace("The Fare", "The Price"))
    with pytest.raises(ValueError, match="approved plan"), open_library(files):
        pytest.fail("An edited book must not select an approved project")


@pytest.mark.parametrize("sidecar", ["", "-shm", "-wal", "-journal"])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_database_and_sidecars_refuse_links(
    tmp_path: Path, files: ContentManager, sidecar: str, link: str
) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"writer data")
    path = files.path(DATABASE + sidecar)
    if path.exists():
        path.rename(tmp_path / "saved")
    if link == "symbolic":
        path.symlink_to(outside)
    else:
        path.hardlink_to(outside)
    with pytest.raises(ValueError, match="link|regular"), open_library(files, writable=True):
        pytest.fail("SQLite must not open linked files")
    assert outside.read_bytes() == b"writer data"


def test_containment_and_immutable_content(files: ContentManager, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="relative"):
        files.write("../escape", b"bad")
    with pytest.raises(ValueError, match="relative"):
        files.read("/absolute")
    (files.root / "exports").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="link"):
        files.write("exports/novel_full.md", b"bad")
    assert not (tmp_path / "novel_full.md").exists()
    digest = files.put("A draft")
    original = files.path(f"work/{digest}")
    before = original.stat()
    assert before.st_nlink == 1 and before.st_mode & 0o077 == 0
    assert files.put("A draft") == digest
    assert original.stat().st_mtime_ns == before.st_mtime_ns
    original.write_text("Author edits")
    with pytest.raises(ValueError, match="checksum"):
        files.text(digest)
    with pytest.raises(FileExistsError):
        files.put("A draft")
    assert original.read_text() == "Author edits"


def test_link_failure_leaves_no_partial_file(
    files: ContentManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("publication failed")

    break_publication(monkeypatch, fail)
    with pytest.raises(OSError, match="publication failed"):
        files.write("chapters/001.md", b"Complete text")
    assert list((files.root / "chapters").iterdir()) == []
