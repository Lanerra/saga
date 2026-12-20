from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from saga.branch import create_branch
from saga.content import ContentManager, decode
from saga.draft import Draft
from saga.library import approve, open_library
from saga.story import Book, Finding, Project, Review

from .examples import FIRST, PLAN, REVIEW, SECOND, Responses, StoryGraph
from .test_cli import invoke


async def test_preview_revision_and_exact_acceptance(semantic_files: ContentManager) -> None:
    files = semantic_files
    graph = StoryGraph()
    replies = Responses(PLAN, FIRST, SECOND, REVIEW)
    await replies.write(files, graph, command="preview")
    assert graph.chapters == [] and replies.embedded == []
    assert not files.path("chapters/001.md").exists()
    with open_library(files) as library:
        assert library.preview and not library.pending
        original = files.get(Draft, library.preview)
    with pytest.raises(ValueError, match="awaits your decision"):
        await Responses().write(files, graph)
    draft = invoke("status", "-p", str(files.root), "--draft", "--explain")
    assert draft.returncode == 0 and FIRST in draft.stdout and "Ready for accept" in draft.stdout
    assert f"Scene 1\n\n[1] {FIRST}" in draft.stdout
    assert "Scene 2\n\n[1] “Keep it,” I say.\n[2] The sail fills." in draft.stdout
    assert "Scene 1, paragraph 1 · Ben → Ada — Ben offered the fare." in draft.stdout
    plain = invoke("status", "-p", str(files.root), "--draft")
    assert f"Scene 1\n\n{FIRST}" in plain.stdout and "[1]" not in plain.stdout
    note = Finding(scene=2, repair="Let a heron startle the passenger.")
    revised = "A heron rises and I flinch."
    rewrite = Responses(revised, REVIEW)
    await rewrite.write(files, graph, command="revise", note=note)
    assert len(rewrite.prompts) == 2 and note.repair in rewrite.prompts[0]
    assert revised in rewrite.prompts[1] and FIRST in rewrite.prompts[1]
    assert graph.chapters == []
    with open_library(files) as library:
        assert library.preview and library.preview != original.digest
        updated = files.get(Draft, library.preview)
        assert original.scenes[0] == updated.scenes[0]
        assert original.scenes[1] != updated.scenes[1]
    submit = Responses()
    await submit.write(files, graph, command="accept")
    assert submit.prompts == [] and submit.embedded == REVIEW.events
    assert graph.chapters[0].scenes == updated.scenes
    assert graph.chapters[0].review == REVIEW
    assert revised in files.read("chapters/001.md").decode()
    with open_library(files) as library:
        assert library.preview is None
    with pytest.raises(ValueError, match="No reviewed draft"):
        await Responses().write(files, graph, command="accept")


async def test_preview_can_hold_a_resumed_automatic_draft(files: ContentManager) -> None:
    graph = StoryGraph()
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(PLAN, FIRST, 503).write(files, graph)
    await Responses(SECOND, REVIEW).write(files, graph, command="preview")
    assert graph.chapters == []
    await Responses().write(files, graph, command="accept")
    assert len(graph.chapters) == 1


async def test_interrupted_author_revision_never_accepts_stale_preview(
    files: ContentManager,
) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph, command="preview")
    note = Finding(scene=2, repair="Let the weather turn.")
    with pytest.raises(httpx.HTTPStatusError):
        await Responses("Rain.", 503).write(files, graph, command="revise", note=note)
    with pytest.raises(ValueError, match="unfinished"):
        await Responses().write(files, graph, command="accept")
    assert graph.chapters == []
    await Responses(REVIEW).write(files, graph)
    await Responses().write(files, graph, command="accept")
    assert files.text(graph.chapters[0].scenes[1]) == "Rain."


async def test_missing_outcome_overrides_successful_summary(files: ContentManager) -> None:
    graph = StoryGraph()
    review = Review(
        summary="The boat made it.", events=["Met.", "Set out."], facts=[], issues=[], coverage=[0]
    )
    with pytest.raises(ValueError, match="Required outcome blocked"):
        await Responses(PLAN, FIRST, SECOND, review, "A bell rang.", review).write(files, graph)
    assert not graph.chapters
    with pytest.raises(ValueError, match="block acceptance"):
        await Responses().write(files, graph, command="accept")
    report = invoke("status", "-p", str(files.root), "--draft")
    assert "Scene 2, missing" in report.stdout and "Blocked until repaired" in report.stdout
    assert not files.path("chapters/001.md").exists()
    repaired = Responses("Ada meets Ben at the Pier.", REVIEW)
    await repaired.write(files, graph)
    assert len(graph.chapters) == 1 and graph.chapters[0].revision == 2
    assert "Ada meets Ben at the Pier." in repaired.prompts[0]


async def test_dedicated_branch_is_independent_and_resumes_publication(
    files: ContentManager, project: Project, tmp_path: Path
) -> None:
    parent = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW, PLAN, FIRST, "Original ending.", REVIEW).write(
        files, parent, 2
    )
    original = files.read("chapters/001.md")
    child = ContentManager(tmp_path / "elsewhere")
    command = invoke("branch", "-p", str(files.root), "--after", "1", "--to", str(child.root))
    assert command.returncode == 0, command.stderr
    assert b"Original ending." not in child.read("branch.json")
    assert not child.path("saga.sqlite").exists()
    book = decode(Book, child.read("book.json"))
    book.outline.chapters[1] = book.outline.chapters[1].model_copy(
        update={"beat": "Ben changes his mind."}
    )
    child.path("book.json").write_text(book.model_dump_json())
    approved = project.model_copy(update={"book": book, "identity": str(uuid4()), "dimensions": 2})
    approve(child, approved)
    graph = StoryGraph()
    graph.fail = "after"
    with pytest.raises(ConnectionError):
        await Responses().write(child, graph)
    graph.fail = ""
    fresh = Responses(PLAN, FIRST, "New ending.", REVIEW)
    await fresh.write(child, graph)
    assert "Ben changes his mind." in fresh.prompts[0]
    assert child.read("chapters/001.md") == original
    assert (
        child.path("chapters/001.md").stat().st_ino != files.path("chapters/001.md").stat().st_ino
    )
    assert b"New ending." in child.read("chapters/002.md")
    assert b"Original ending." in files.read("chapters/002.md")
    assert len(graph.chapters) == 2 and graph.chapters[0].digest != parent.chapters[0].digest
    assert graph.chapters[0].scene_embeddings == [[0.1, 0.2]] * 2
    with open_library(files) as library:
        assert library.accepted == parent.chapters


async def test_branch_rejects_nested_paths_and_changed_opening(
    files: ContentManager, project: Project, tmp_path: Path
) -> None:
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, StoryGraph())
    child = ContentManager(tmp_path / "other")
    with open_library(files) as library:
        with pytest.raises(ValueError, match="outside"):
            create_branch(library, ContentManager(files.root / "other"), 1)
        with pytest.raises(ValueError, match="accepted"):
            create_branch(library, child, 2)
        create_branch(library, child, 1)
        with pytest.raises(FileExistsError):
            create_branch(library, child, 1)
    candidate = decode(Book, child.read("book.json"))
    candidate.outline.chapters[0] = candidate.outline.chapters[0].model_copy(
        update={"title": "Overwrite"}
    )
    child.path("book.json").write_text(candidate.model_dump_json())
    with pytest.raises(ValueError, match="after the opening"):
        approve(child, project.model_copy(update={"book": candidate}))
    child.path("branch.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        approve(child, project.model_copy(update={"book": candidate}))
    assert not child.path("saga.sqlite").exists()


async def test_exact_edit_stays_unpublished_through_interrupted_review(
    files: ContentManager,
) -> None:
    from saga.draft import Replacement

    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph, command="preview")
    for old, new in (("nothing", "match"), ("a", "two"), (FIRST, ""), (FIRST, FIRST)):
        with pytest.raises(ValueError, match="exactly once|different, nonempty"):
            await Responses().write(
                files, graph, command="revise", note=Replacement(scene=1, old=old, new=new)
            )
    replacement = Replacement(scene=1, old="coin", new="silver coin")
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(503).write(files, graph, command="revise", note=replacement)
    with pytest.raises(ValueError, match="unfinished"):
        await Responses().write(files, graph, command="accept")
    resumed = Responses(REVIEW)
    await resumed.write(files, graph)
    assert not graph.chapters and len(resumed.prompts) == 1
    assert (
        FIRST.replace("coin", "silver coin") in resumed.prompts[0]
        and "The sail fills." in resumed.prompts[0]
    )
    await Responses().write(files, graph, command="accept")
    assert files.text(graph.chapters[0].scenes[0]) == FIRST.replace("coin", "silver coin")
    assert files.text(graph.chapters[0].scenes[1]) == SECOND


async def test_unchanged_author_revision_is_visible(
    files: ContentManager, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph, command="preview")
    note = Finding(scene=1, repair="Make the coin silver.")
    repeat = Responses(FIRST, REVIEW)
    await repeat.write(files, graph, command="revise", note=note)
    assert "unchanged text" in capsys.readouterr().out
    assert note.repair in repeat.prompts[-1] and note.repair in repeat.prompts[0]
    inspection = invoke("status", "-p", str(files.root), "--draft")
    assert "text unchanged" in inspection.stdout and not graph.chapters


async def test_unchanged_automatic_repair_is_visible(files: ContentManager) -> None:
    graph = StoryGraph()
    missing = REVIEW.model_copy(update={"coverage": [0]})
    with pytest.raises(ValueError, match="Required outcome blocked"):
        await Responses(PLAN, FIRST, SECOND, missing, SECOND, missing).write(files, graph)
    draft = invoke("status", "-p", str(files.root), "--draft", "--explain")
    assert draft.returncode == 0 and "text unchanged" in draft.stdout
    assert "Scene 2, missing" in draft.stdout and "Blocked until repaired" in draft.stdout
    assert not graph.chapters


async def test_restore_preview_after_interrupt_before_offline_index(files: ContentManager) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph, command="preview")
    with open_library(files, writable=True) as library, library.database as database:
        before = library.preview
        database.execute("DELETE FROM preview")
    await Responses().write(files, graph)
    with open_library(files) as library:
        assert library.preview == before and not library.accepted
    await Responses().write(files, graph, command="accept")
    assert len(graph.chapters) == 1


async def test_request_preview_on_already_blocked_chapter(strict_files: ContentManager) -> None:
    graph = StoryGraph()
    review = REVIEW.model_copy(update={"coverage": [0]})
    with pytest.raises(ValueError, match="blocked"):
        await Responses(PLAN, FIRST, SECOND, review).write(strict_files, graph)
    await Responses().write(strict_files, graph, command="preview")
    with pytest.raises(ValueError, match="awaits your decision"):
        await Responses().write(strict_files, graph)
    with pytest.raises(ValueError, match="block acceptance"):
        await Responses().write(strict_files, graph, command="accept")
    assert not graph.chapters
