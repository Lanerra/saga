from pathlib import Path

import pytest

from saga.content import ContentManager, decode, replace_private
from saga.editing import inspire, rename
from saga.history import editable, history, save_plan, step
from saga.story import Book

from .test_cli import invoke


def test_rename_distinguishes_overlapping_names_and_includes_rules() -> None:
    path = Path(__file__).parents[1] / "docs/examples/the-dry-atlas.json"
    data = decode(Book, path.read_bytes()).model_dump()
    data["premise"] = "harbor's harbor chart at the harbor. harbors Harbor"
    chapter = data["outline"]["chapters"][0]
    chapter["required_phrases"] = ["harbor"]
    for change in rename(data, "harbor", "quay"):
        change.apply(data)
    plan = Book.model_validate(data)
    assert plan.premise == "quay's harbor chart at the quay. harbors Harbor"
    assert plan.outline.names("object") == ["harbor chart"]
    assert chapter["scenes"][1]["place"] == "quay"
    assert chapter["required_phrases"] == ["quay"]
    with pytest.raises(ValueError, match="unused"):
        rename(data, "quay", "IVO")
    with pytest.raises(ValueError, match="opening"):
        rename({**data, "branch": "b" * 64}, "quay", "sea")


def test_saved_history_rejects_external_edits_and_clears_redo(
    tmp_path: Path, planned_book: Book
) -> None:
    files = ContentManager(tmp_path)
    files.write("book.json", planned_book.encode())
    for target in (100, 200):
        save_plan(files, editable(files), planned_book.model_copy(update={"target_words": target}))
    step(files, redo=False)
    assert editable(files).target_words == 100
    save_plan(files, editable(files), planned_book)
    assert history(files, editable(files)).future == []
    replace_private(
        files.path("book.json"), planned_book.model_copy(update={"target_words": 900}).encode()
    )
    with pytest.raises(ValueError, match="No matching"):
        step(files, redo=False)
    assert editable(files).target_words == 900


def test_rename_cli_is_offline_and_preview_is_read_only(planned_book: Book) -> None:
    Path("book.json").write_bytes(planned_book.encode())
    args = ("rename", "-p", ".", "Ada", "Rose")
    preview = invoke(*args)
    assert preview.returncode == 0 and "Preview only" in preview.stdout
    assert Path("book.json").read_bytes() == planned_book.encode()
    assert not Path("plan-history.json").exists()
    for command, expected in [
        ((*args, "--apply"), "Rose"),
        (("undo", "-p", "."), "Ada"),
        (("redo", "-p", "."), "Rose"),
    ]:
        assert invoke(*command).returncode == 0
        assert decode(Book, Path("book.json").read_bytes()).outline.viewpoints[0] == expected
    assert invoke("inspire", "person").stdout.strip()
    for category in ("person", "place", "thing"):
        first = inspire(category, [])
        assert inspire(category, [first]) != first
