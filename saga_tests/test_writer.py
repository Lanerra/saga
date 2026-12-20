import httpx
import pytest

from saga.content import ContentManager
from saga.library import open_library
from saga.story import Finding, Record

from .examples import FINDINGS, FIRST, PLAN, REVIEW, SECOND, Responses, StoryGraph


async def test_generation_continuity_export_and_completed_reopen(files: ContentManager) -> None:
    graph = StoryGraph()
    first = Responses(PLAN, FIRST, SECOND, REVIEW)
    await first.write(files, graph)
    assert FIRST in first.prompts[2]
    premise = "Ada must get Ben across before dawn."
    voice = "First person, present tense."
    assert all(prompt.count(premise) == prompt.count(voice) == 1 for prompt in first.prompts)
    for draft in first.prompts[1:3]:
        assert draft.index("Turn to end on") < draft.index(premise) < draft.index(voice)
    review = first.prompts[3]
    assert (
        review.index("[1] “Keep it,” I say.\n[2] The sail fills.")
        < review.index(premise)
        < review.index(voice)
    )
    assert all("Ada brings Ben to safety." not in prompt for prompt in first.prompts)
    assert "Ada meets Ben at the Pier." in first.prompts[0]
    assert "Ada meets Ben at the Pier." not in first.prompts[1]
    assert "Turn to end on — Ask" in first.prompts[1] and "Pay" not in first.prompts[1]
    assert "Turn to end on — Pay" in first.prompts[2]
    assert "This is the final scene" not in first.prompts[2]
    assert "Planned viewpoint and place — Ada at Pier" in first.prompts[3]
    assert "Planned viewpoint and place — Ben at Pier" in first.prompts[3]
    assert "Planned turn — Pay" in first.prompts[3]
    with open_library(files) as library, pytest.raises(ValueError, match="Finish every"):
        library.export()

    later = Responses(PLAN, "Ada lets Ben take the tiller.", "We drift across.", REVIEW)
    await later.write(files, graph)
    assert all(
        REVIEW.summary and REVIEW.summary in prompt and REVIEW.facts[0].detail in prompt
        for prompt in later.prompts
    )
    assert SECOND in later.prompts[0]
    assert "This is the final scene" not in later.prompts[1]
    assert "This is the final scene" in later.prompts[2]
    assert graph.requests == [(1, ["Ada", "Ben", "Pier"], []), (2, ["Ada", "Ben"], [])]
    assert graph.chapters[1].previous == graph.chapters[0].digest
    with open_library(files) as library:
        output = library.export()
        expected = f"# The Fare\n\n## 1. Arrival\n\n{FIRST}\n\n* * *\n\n{SECOND}\n\n## 2. Departure\n\nAda lets Ben take the tiller.\n\n* * *\n\nWe drift across.\n"
        assert output.read_bytes() == expected.encode()
        before = output.stat().st_mtime_ns
        assert library.export().stat().st_mtime_ns == before
    await Responses().write(files, graph)
    assert len(graph.chapters) == 2


async def test_full_length_reopen_and_bounded_history(long_book: ContentManager) -> None:
    graph = StoryGraph()
    for start, stop in [(1, 38), (38, 121)]:
        script: list[str | Record] = []
        for number in range(start, stop):
            first = f"Ada meets Ben {number}" + " sail" * 496
            second = f"At dusk {number}" + " rain" * 497
            review = REVIEW.model_copy(update={"summary": f"Day {number} ended."})
            script.extend([PLAN, first, second, review])
        replies = Responses(*script)
        await replies.write(long_book, graph, limit=stop - start)
        assert len(graph.chapters) == stop - 1
        assert len(replies.prompts) == 4 * (stop - start)
        prompt = replies.prompts[-1]
        assert f"Day {stop - 2} ended." in prompt and f"Day {stop - 4} ended." in prompt
        assert f"Day {stop - 5} ended." not in prompt and "Day 1 ended." not in prompt
    with open_library(long_book) as library:
        output = library.export().read_text()
        assert output.count("\n## ") == 120 and output.count("\n* * *\n") == 120
        assert output.count(" sail") == 496 * 120 and output.count(" rain") == 497 * 120
    await Responses().write(long_book, graph)


async def test_graph_context_keeps_a_detail_missing_from_the_summary(files: ContentManager) -> None:
    graph = StoryGraph()
    claim = "Ada had accused Ben of altering the seventh ticket."
    first = f"Ada counted the boats.\n\n{claim}\n\nAda tied off the rope."
    await Responses(PLAN, first, SECOND, REVIEW).write(files, graph)
    continuation = Responses(PLAN, "Ada helps Ben.", "We row.", REVIEW)
    await continuation.write(files, graph)
    for prompt in continuation.prompts:
        assert prompt.count(claim) == 1 and prompt.count(SECOND) == 1
        assert "counted the boats" not in prompt and "tied off" not in prompt


@pytest.mark.parametrize("completed", [0, 1, 2, 3])
async def test_resume_starts_at_failed_model_call(files: ContentManager, completed: int) -> None:
    graph = StoryGraph()
    script: list[str | Record] = [PLAN, FIRST, SECOND, REVIEW]
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(*script[:completed], 503).write(files, graph)
    assert not graph.chapters
    remaining = Responses(*script[completed:])
    await remaining.write(files, graph)
    assert len(remaining.prompts) == len(script) - completed
    assert len(graph.chapters) == 1


@pytest.mark.parametrize("completed", [1, 2, 3])
async def test_resume_keeps_successful_writes_before_next_checkpoint(
    files: ContentManager, completed: int
) -> None:
    graph = StoryGraph()
    script: list[str | Record] = [PLAN, FIRST, SECOND, REVIEW]
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(*script[:completed], 503).write(files, graph)
    # A crash can leave successful node writes without the following checkpoint.
    with open_library(files, writable=True) as library, library.database as database:
        result = database.execute(
            "DELETE FROM checkpoints WHERE checkpoint_id = (SELECT max(checkpoint_id) FROM checkpoints)"
        )
        assert result.rowcount == 1
    await Responses(*script[completed:]).write(files, graph)
    assert len(graph.chapters) == 1


@pytest.mark.parametrize("failure", ["before", "after"])
async def test_graph_interruption_replays_only_prepared_publication(
    files: ContentManager, failure: str
) -> None:
    graph = StoryGraph()
    graph.fail = failure
    with pytest.raises(ConnectionError, match=failure):
        await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph)
    with open_library(files) as library:
        assert not library.accepted
        assert library.pending is not None
        prepared = library.pending
    assert not files.path("chapters/001.md").exists()
    graph.fail = ""
    await Responses().write(files, graph)
    assert graph.chapters == [prepared]
    with open_library(files) as library:
        assert library.accepted == [prepared] and library.pending is None


async def test_revision_reviews_exact_new_scenes_before_publication(files: ContentManager) -> None:
    graph = StoryGraph()
    revised = "Ada and Ben wait in silence."
    responses = Responses(PLAN, FIRST, SECOND, FINDINGS, revised, REVIEW)
    await responses.write(files, graph)
    assert FINDINGS.issues[0].repair in responses.prompts[4] and FIRST in responses.prompts[4]
    assert len(responses.prompts) == 6
    assert revised in responses.prompts[5] and FIRST not in responses.prompts[5]
    assert "[1] “Keep it,” I say.\n[2] The sail fills." in responses.prompts[5]
    assert len(graph.chapters) == 1 and graph.chapters[0].revision == 1
    assert graph.chapters[0].review == REVIEW
    assert files.text(graph.chapters[0].scenes[1]) == SECOND
    assert FIRST.encode() not in files.read("chapters/001.md")


async def test_partial_revision_resumes_only_the_requested_scene(files: ContentManager) -> None:
    graph = StoryGraph()
    note = Finding(scene=2, repair="Show the sail filling.")
    review = REVIEW.model_copy(update={"issues": [note]})
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(PLAN, FIRST, SECOND, review, 503).write(files, graph)
    assert not graph.chapters
    responses = Responses("The sail cracks overhead.", REVIEW)
    await responses.write(files, graph)
    assert len(responses.prompts) == 2
    assert "Write scene 2 of 2" in responses.prompts[0]
    assert note.repair in responses.prompts[0] and FIRST in responses.prompts[0]
    assert SECOND not in responses.prompts[1]
    assert files.text(graph.chapters[0].scenes[0]) == FIRST


async def test_author_exceptions_retain_observed_findings(files: ContentManager) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, FINDINGS, FIRST, FINDINGS).write(files, graph)
    assert graph.chapters[0].review.issues == FINDINGS.issues
    assert graph.chapters[0].revision == 1


async def test_strict_review_pause_and_explicit_continuation(strict_files: ContentManager) -> None:
    graph = StoryGraph()
    with pytest.raises(ValueError, match="Strict review blocked"):
        await Responses(PLAN, FIRST, SECOND, FINDINGS).write(strict_files, graph)
    assert not graph.chapters
    with open_library(strict_files) as library:
        assert not library.accepted and library.pending is None
    retry = Responses("Ada waves to Ben.", REVIEW)
    await retry.write(strict_files, graph)
    assert FIRST in retry.prompts[0] and FINDINGS.issues[0].repair in retry.prompts[0]
    assert graph.chapters[0].review == REVIEW
    assert graph.chapters[0].revision == 1


async def test_semantic_recall_uses_current_beat_and_approved_events(
    semantic_files: ContentManager,
) -> None:
    graph = StoryGraph()
    script = Responses(PLAN, FIRST, SECOND, REVIEW, PLAN, "Ada steers past Ben.", "Dawn.", REVIEW)
    await script.write(semantic_files, graph, limit=2)
    assert script.embedded == [*REVIEW.events, "Ada brings Ben to safety.", *REVIEW.events]
    assert graph.requests[1] == (2, ["Ada", "Ben"], [0.1, 0.2])
    assert [item.scene_embeddings for item in graph.chapters] == [[[0.1, 0.2], [0.1, 0.2]]] * 2


async def test_unobserved_findings_do_not_allow_publication(files: ContentManager) -> None:
    graph = StoryGraph()
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(PLAN, FIRST, SECOND, FINDINGS, FIRST, 500).write(files, graph)
    assert not graph.chapters
    with open_library(files) as library:
        assert library.pending is None and library.accepted == []


async def test_invalid_facts_do_not_reach_graph(files: ContentManager) -> None:
    graph = StoryGraph()
    with pytest.raises(ValueError, match="Both names"):
        await Responses(PLAN, "Benny greets Ada.", SECOND, REVIEW).write(files, graph)
    assert not graph.chapters
    corrected = REVIEW.model_copy(update={"facts": []})
    await Responses(corrected).write(files, graph)
    assert graph.chapters[0].review == corrected
    assert graph.chapters[0].mentions == [["Ada"], []]


async def test_citations_are_bound_to_the_actual_scene(files: ContentManager) -> None:
    graph = StoryGraph()
    with pytest.raises(ValueError, match="Both names"):
        await Responses(PLAN, "Ada waves from the Pier.", "Ben rows away.", REVIEW).write(
            files, graph
        )
    assert not graph.chapters
    revision = Responses(REVIEW.model_copy(update={"facts": []}))
    await revision.write(files, graph)
    assert graph.chapters[0].mentions == [["Ada", "Pier"], ["Ben"]]
    assert "Names available for facts in scene 1 — Ada, Pier" in revision.prompts[0]


async def test_edited_chapter_stops_before_new_requests(files: ContentManager) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph)
    files.path("chapters/001.md").write_bytes(b"Writer's own version")
    with pytest.raises(ValueError, match="checksum"):
        await Responses().write(files, graph)
    assert files.read("chapters/001.md") == b"Writer's own version"


async def test_author_file_conflict_precedes_drafting_and_graph_commit(
    files: ContentManager,
) -> None:
    graph = StoryGraph()
    files.write("chapters/001.md", b"Handwritten story")
    with pytest.raises(FileExistsError, match="Unaccepted manuscript"):
        await Responses().write(files, graph)
    assert not graph.requests and not graph.chapters
    assert files.read("chapters/001.md") == b"Handwritten story"


async def test_recover_between_manuscript_write_and_acceptance(files: ContentManager) -> None:
    graph = StoryGraph()
    graph.fail = "after"
    with pytest.raises(ConnectionError):
        await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph)
    with open_library(files) as library:
        assert library.pending is not None
        target = files.write("chapters/001.md", library.verify(library.pending))
        before = target.stat()
    graph.fail = ""
    await Responses().write(files, graph)
    assert target.stat().st_ino == before.st_ino
    with open_library(files) as library:
        assert library.accepted == graph.chapters and library.pending is None


async def test_export_refuses_author_edits_and_draft_substitution(files: ContentManager) -> None:
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW, PLAN, "Ben thanks Ada.", "Morning.", REVIEW).write(
        files, graph, limit=2
    )
    with open_library(files) as library:
        output = library.export()
        output.write_bytes(b"Author line edits")
        with pytest.raises(FileExistsError):
            library.export()
    assert output.read_bytes() == b"Author line edits"
    files.path("chapters/001.md").write_text("Not reviewed")
    with pytest.raises(ValueError, match="checksum"), open_library(files) as library:
        library.export()
    assert output.read_bytes() == b"Author line edits"


async def test_preview_retries_a_staged_publication_without_writing_the_next_chapter(
    files: ContentManager,
) -> None:
    graph = StoryGraph()
    graph.fail = "after"
    with pytest.raises(ConnectionError, match="after"):
        await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph)
    graph.fail = ""
    await Responses().write(files, graph, command="preview")
    with open_library(files) as library:
        assert library.accepted == graph.chapters and len(graph.chapters) == 1
        assert not library.pending and not library.preview
