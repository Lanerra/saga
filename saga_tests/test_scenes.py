from pathlib import Path

import httpx
import pytest

from saga.content import ContentManager
from saga.draft import Draft, Replacement
from saga.library import open_library
from saga.story import (
    Account,
    Assessment,
    Book,
    Finding,
    Project,
    Reading,
    SceneChapter,
    SceneEvidence,
)

from .conftest import create_book
from .examples import FIRST, SECOND, Responses, StoryGraph
from .test_cli import invoke

OPENING = FIRST + "\n\nI point to the boat."
CLEAR = Reading(
    issues=[],
    coverage=[SceneEvidence(action=1, end=2), SceneEvidence(action=1, end=2)],
    transitions=[True],
)
MISS = Reading(
    issues=[],
    coverage=[SceneEvidence(action=1, end=0), SceneEvidence(action=1, end=2)],
    transitions=[True],
)
MEMORY = Account(events=["A coin is offered.", "Ada refuses."], facts=[])


@pytest.fixture
def planned_files(tmp_path: Path, planned_book: Book, project: Project) -> ContentManager:
    return create_book(tmp_path, project.model_copy(update={"book": planned_book, "dimensions": 2}))


async def test_author_decision_precedes_memory_and_embeddings(
    planned_files: ContentManager,
) -> None:
    files = planned_files
    graph = StoryGraph()
    replies = Responses(OPENING, SECOND, MISS)
    await replies.write(files, graph, command="preview")
    assert len(replies.prompts) == 3 and replies.embedded == [] and not graph.chapters
    result = invoke("status", "-p", str(files.root), "--draft", "--explain")
    assert result.returncode == 0, result.stderr
    assert "Scene 1, missing" in result.stdout and "author" in result.stdout.lower()
    assert "Scene 1, paragraph 1 — " + FIRST in result.stdout
    assert "Scene 1 → 2" in result.stdout
    approval = Responses(MEMORY)
    await approval.write(files, graph, command="accept")
    assert len(approval.prompts) == 1 and approval.embedded == MEMORY.events
    assert "Ada points to the boat." not in approval.prompts[0]
    (chapter,) = graph.chapters
    assert chapter.author_approved and chapter.review.coverage == [1, 0, 1, 2]
    assert [files.text(item) for item in chapter.scenes] == [OPENING, SECOND]
    with open_library(files) as library:
        assert library.accepted == [chapter] and library.preview is None
    result = invoke("status", "-p", str(files.root), "--chapter", "1", "--explain")
    assert result.returncode == 0 and "Scene 1, paragraph 0" not in result.stdout
    assert "author" in result.stdout.lower()


async def test_human_decision_never_bypasses_literal_or_strict_rules(
    tmp_path: Path, planned_book: Book, project: Project
) -> None:
    for mode in ("strict", "order", "forbidden", "required"):
        book = planned_book.model_copy(deep=True)
        chapter = book.outline.chapters[0]
        assert isinstance(chapter, SceneChapter)
        if mode == "strict":
            book = book.model_copy(update={"quality": "strict"})
        if mode == "order":
            chapter.scenes[0].phrases_in_order.extend(["boat", "coin"])
        if mode == "forbidden":
            chapter.forbidden_phrases.append("COIN")
        if mode == "required":
            chapter.required_phrases.append("LOOK BELOW")
        files = create_book(
            tmp_path / mode,
            project.model_copy(update={"book": Book.model_validate(book.model_dump())}),
        )
        graph = StoryGraph()
        await Responses(OPENING, SECOND, MISS if mode == "strict" else CLEAR).write(
            files, graph, command="preview"
        )
        with pytest.raises(ValueError, match="block acceptance"):
            await Responses().write(files, graph, command="accept")
        assert not graph.chapters and not files.path("chapters/001.md").exists()


async def test_suggestions_do_not_rewrite_or_block_automatic_publication(
    planned_files: ContentManager,
) -> None:
    note = Finding(scene=1, paragraph=1, repair="Vary the rhythm.", blocking=False)
    graph = StoryGraph()
    replies = Responses(OPENING, SECOND, CLEAR.model_copy(update={"issues": [note]}), MEMORY)
    await replies.write(planned_files, graph)
    (chapter,) = graph.chapters
    assert chapter.review.issues == [note] and chapter.revision == 0 and not chapter.author_approved
    assert len(replies.prompts) == 4
    with open_library(planned_files) as library:
        assert library.accepted == [chapter]


async def test_manual_edit_rechecks_transition_and_never_rewrites_other_scenes(
    planned_files: ContentManager,
) -> None:
    files = planned_files
    graph = StoryGraph()
    await Responses(OPENING, SECOND, CLEAR).write(files, graph, command="preview")
    broken = CLEAR.model_copy(update={"transitions": [False]})
    correction = Responses(broken)
    await correction.write(
        files, graph, command="revise", note=Replacement(scene=1, old="point to", new="burn")
    )
    (prompt,) = correction.prompts
    assert "I burn the boat." in prompt and "The sail fills." in prompt
    with open_library(files) as library:
        assert library.preview
        draft = files.get(Draft, library.preview)
        assert draft.scenes[1] == draft.originals[1] and draft.review
        report = files.get(Assessment, draft.review)
        assert report.transitions == [False] and report.blocked(library.project.book)
    result = invoke("status", "-p", str(files.root), "--draft", "--explain")
    assert "Scene 1 → 2" in result.stdout and "I burn the boat." in result.stdout
    assert "I point to the boat." in result.stdout
    assert graph.chapters == []


@pytest.mark.parametrize("rewritten", [FIRST, FIRST + " It gleams."])
async def test_automatic_repairs_stop_on_no_progress(
    tmp_path: Path, planned_book: Book, project: Project, rewritten: str
) -> None:
    book = planned_book.model_copy(update={"revision_limit": 5, "quality": "strict"})
    files = create_book(tmp_path, project.model_copy(update={"book": book}))
    graph = StoryGraph()
    responses = Responses(FIRST, SECOND, MISS, rewritten, *([MISS] if rewritten != FIRST else []))
    with pytest.raises(ValueError, match="progress"):
        await responses.write(files, graph)
    assert responses.responses == [] and not graph.chapters
    with pytest.raises(ValueError, match="progress"):
        await Responses().write(files, graph)
    correction = Responses(CLEAR)
    await correction.write(
        files, graph, command="revise", note=Replacement(scene=1, old=rewritten, new=OPENING)
    )
    await Responses(MEMORY).write(files, graph, command="accept")
    assert graph.chapters[0].revision == 2 and graph.chapters[0].review.coverage == [1, 2, 1, 2]


async def test_account_failure_resumes_after_review_without_rewriting(
    planned_files: ContentManager,
) -> None:
    graph = StoryGraph()
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(OPENING, SECOND, CLEAR, 503).write(planned_files, graph)
    assert not graph.chapters and not planned_files.path("chapters/001.md").exists()
    retry = Responses(MEMORY)
    await retry.write(planned_files, graph)
    assert retry.embedded == MEMORY.events and len(retry.prompts) == 1
    assert [planned_files.text(item) for item in graph.chapters[0].scenes] == [OPENING, SECOND]


async def test_broad_recall_uses_whole_short_scene_without_unverified_claims(
    planned_files: ContentManager,
) -> None:
    from saga.story import Fact

    source = OPENING + "\n\nA faded stamp reads WREN-63."
    memory = Account(
        events=["She lost the fare.", "She lost the fare."],
        facts=[
            Fact(
                scene=1,
                paragraph=1,
                subject="Ben",
                target="Ada",
                kind="possession",
                detail="Ada owns the coin.",
            )
        ],
    )
    graph = StoryGraph()
    await Responses(source, SECOND, CLEAR, memory).write(planned_files, graph)
    draft = Responses("Rope.\nLantern.", "Dawn.\nLand.", CLEAR)
    await draft.write(planned_files, graph, command="preview")
    for prompt in draft.prompts:
        assert source in prompt and SECOND in prompt
        assert "Ada owns the coin." not in prompt and "She lost the fare." not in prompt
    assert len(draft.embedded) == 1
    assert graph.requests[1][1] == ["Ada", "Ben", "Pier"]
    timeline = invoke("status", "-p", str(planned_files.root), "--character", "Ada")
    assert "Last recorded observations" not in timeline.stdout
    assert "Ada owns the coin." not in timeline.stdout and FIRST in timeline.stdout
    explained = invoke("status", "-p", str(planned_files.root), "--draft", "--explain")
    assert explained.returncode == 0 and "WREN-63" in explained.stdout
    assert "Ada owns the coin." not in explained.stdout


@pytest.mark.parametrize("publish_next", [False, True])
async def test_recall_ranks_original_prose_across_accepted_scenes_only(
    planned_files: ContentManager, publish_next: bool
) -> None:
    from saga.config.settings import Settings
    from saga.memory import recall
    from saga.model import Model

    line = "A lantern bears a faded stamp, WREN-63."
    graph = StoryGraph()
    await Responses(OPENING + "\n\n" + line, SECOND, CLEAR, MEMORY).write(planned_files, graph)
    await Responses("Stamp.\nAnother scene.", "Dawn.\nLand.", CLEAR).write(
        planned_files, graph, command="preview"
    )
    if publish_next:
        await Responses(MEMORY).write(planned_files, graph, command="accept")
    settings = Settings(
        model="writer",
        embedding_url="http://localhost:11434",
        embedding_model="example",
        dimensions=2,
    )
    query = "Which code was printed?"
    replies = Responses()
    with open_library(planned_files) as library:
        async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
            matches = await recall(planned_files, library.accepted, query, Model(settings, client))
    hit = matches[0]
    assert (hit.number, hit.scene, hit.paragraph, hit.text) == (1, 1, 3, line)
    assert replies.embedded[0] == query
    assert replies.embedded[-1] == line
    assert ("Another scene." in replies.embedded) == publish_next
    assert not replies.prompts


async def test_literal_recall_is_offline_and_skips_held_work(files: ContentManager) -> None:
    from .examples import PLAN, REVIEW

    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph)
    await Responses(PLAN, "Ben hands Ada a secret coin.", SECOND, REVIEW).write(
        files, graph, command="preview"
    )
    Path("saga.env").write_text("SAGA_BAD=must-not-read\n")
    result = invoke("recall", "-p", str(files.root), "COIN")
    assert result.returncode == 0, result.stderr
    assert "Chapter 1, scene 1, paragraph 1" in result.stdout
    assert FIRST in result.stdout and "secret" not in result.stdout
    assert invoke("recall", "-p", str(files.root), "  ").returncode == 1


async def test_long_chapter_recall_persists_ranked_passage_and_checks_bounds(
    planned_files: ContentManager,
) -> None:
    from saga.story import Reference

    graph = StoryGraph()
    source = OPENING + "\n\n" + ("Wide water. " * 230) + "\n\nI stow my lantern.\n\nIt is amber."
    await Responses(source, SECOND, CLEAR, MEMORY).write(planned_files, graph)
    future = Responses("Rope.\nLantern.", "Dawn.\nLand.", CLEAR, MEMORY)
    await future.write(planned_files, graph)
    newest = graph.chapters[-1]
    assert newest.references == [Reference(number=1, scene=1, similarity=0.8, paragraph=4)]
    assert "I stow my lantern." in future.prompts[0] and "Wide water." not in future.prompts[0]
    assert "It is amber." in future.prompts[0]
    report = invoke("status", "-p", str(planned_files.root), "--chapter", "2", "--explain")
    assert report.returncode == 0 and "I stow my lantern." in report.stdout
    assert "paragraph 4" in report.stdout and "Wide water." not in report.stdout
    with open_library(planned_files) as library:
        assert library.accepted == graph.chapters
        library.accepted.pop()
        corrupt = newest.model_copy(
            update={"references": [Reference(number=1, scene=1, similarity=0.8, paragraph=9)]}
        )
        with pytest.raises(ValueError, match="paragraph"):
            library.verify(corrupt)


async def test_review_concerns_pause_for_author_without_rewriting(
    planned_files: ContentManager,
) -> None:
    graph = StoryGraph()
    complaint = Finding(scene=1, paragraph=1, repair="Replace the kinship term.", blocking=True)
    replies = Responses(OPENING, SECOND, CLEAR.model_copy(update={"issues": [complaint]}))
    with pytest.raises(ValueError, match="author"):
        await replies.write(planned_files, graph)
    assert len(replies.prompts) == 3 and not graph.chapters
    with pytest.raises(ValueError, match="decision"):
        await Responses().write(planned_files, graph)
    revised = Responses(OPENING + "\nI nod.", CLEAR)
    await revised.write(
        planned_files, graph, command="revise", note=Finding(scene=1, repair="Have me nod.")
    )
    assert "Have me nod." in revised.prompts[0] and complaint.repair not in revised.prompts[0]
    await Responses(MEMORY).write(planned_files, graph, command="accept")
    assert graph.chapters[0].author_approved and graph.chapters[0].revision == 1


async def test_automatic_author_repairs_apply_only_literal_rules(
    tmp_path: Path, planned_book: Book, project: Project
) -> None:
    planned_book.outline.chapters[0].required_phrases.append("WAIT")
    checked = Book.model_validate(planned_book.model_dump())
    files = create_book(tmp_path, project.model_copy(update={"book": checked}))
    graph = StoryGraph()
    complaint = Finding(scene=1, paragraph=1, repair="Change Ada's name.", blocking=True)
    rewritten = SECOND + " WAIT."
    replies = Responses(
        OPENING, SECOND, CLEAR.model_copy(update={"issues": [complaint]}), rewritten, CLEAR, MEMORY
    )
    await replies.write(files, graph)
    assert complaint.repair not in replies.prompts[3]
    assert "WAIT" in replies.prompts[3] and "The sail fills." in replies.prompts[3]
    assert [files.text(item) for item in graph.chapters[0].scenes] == [OPENING, rewritten]


async def test_exact_identifier_is_found_without_an_embedding_request(
    planned_files: ContentManager,
) -> None:
    from saga.memory import find_phrase

    graph = StoryGraph()
    await Responses(OPENING + "\n\nWREN-63.", SECOND, CLEAR, MEMORY).write(planned_files, graph)
    with open_library(planned_files) as library:
        result = find_phrase(planned_files, library.accepted, "wren-63")
    assert len(result) == 1 and result[0].text == "WREN-63."


async def test_chapter_phrase_assigned_to_early_scene_never_triggers_a_later_rewrite(
    tmp_path: Path, project: Project, planned_book: Book
) -> None:
    chapter = planned_book.outline.chapters[0]
    assert isinstance(chapter, SceneChapter)
    chapter.required_phrases.append("WAIT")
    chapter.scenes[0].phrases_in_order.extend(["coin", "WAIT"])
    book = Book.model_validate(planned_book.model_dump())
    files = create_book(tmp_path, project.model_copy(update={"book": book}))
    graph = StoryGraph()
    corrected = OPENING + ' I say "WAIT".'
    replies = Responses(OPENING, SECOND, CLEAR, corrected, CLEAR, MEMORY)
    await replies.write(files, graph)
    assert "WAIT" in replies.prompts[0] and "WAIT" not in replies.prompts[1]
    assert [files.text(item) for item in graph.chapters[0].scenes] == [corrected, SECOND]


async def test_redraft_omits_rejected_prose_and_resumes_the_same_instruction(
    planned_files: ContentManager,
) -> None:
    from saga.draft import Revision

    graph = StoryGraph()
    rejected = "The stranger at the gate pockets the fare."
    note = Revision(scene=2, repair="Have me refuse it quietly.", redraft=True)
    await Responses(
        OPENING,
        rejected,
        CLEAR.model_copy(
            update={"coverage": [SceneEvidence(action=1, end=2), SceneEvidence(action=0, end=0)]}
        ),
    ).write(planned_files, graph, command="preview")
    interrupted = Responses(503)
    with pytest.raises(httpx.HTTPStatusError):
        await interrupted.write(planned_files, graph, command="revise", note=note)
    retry = Responses(SECOND, CLEAR)
    await retry.write(planned_files, graph)
    assert interrupted.prompts[0] == retry.prompts[0]
    assert rejected not in retry.prompts[0] and note.repair in retry.prompts[0]
    assert OPENING in retry.prompts[0] and "Ada refuses the fare." in retry.prompts[0]
    assert note.repair in retry.prompts[1] and not graph.chapters
    await Responses(MEMORY).write(planned_files, graph, command="accept")
    assert [planned_files.text(item) for item in graph.chapters[0].scenes] == [OPENING, SECOND]


async def test_exact_recall_of_a_vector_book_needs_no_settings(
    planned_files: ContentManager,
) -> None:
    graph = StoryGraph()
    await Responses(OPENING, SECOND, CLEAR, MEMORY).write(planned_files, graph)
    Path("saga.env").write_text("SAGA_BAD=must-not-read\n")
    output = invoke("recall", "-p", str(planned_files.root), "COIN")
    assert output.returncode == 0 and FIRST in output.stdout
    wrong = invoke(
        "recall", "-p", str(planned_files.root), "How did they travel?", SAGA_MODEL="different"
    )
    assert wrong.returncode == 1 and FIRST not in wrong.stderr


async def test_held_draft_distinguishes_exact_rules_from_model_objections(
    tmp_path: Path, planned_book: Book, project: Project
) -> None:
    planned_book.outline.chapters[0].required_phrases.append("WAIT")
    files = create_book(
        tmp_path,
        project.model_copy(update={"book": Book.model_validate(planned_book.model_dump())}),
    )
    await Responses(OPENING, SECOND, MISS).write(files, StoryGraph(), command="preview")
    result = invoke("status", "-p", str(files.root), "--draft")
    assert result.returncode == 0
    assert "Reviewer concern in scene 1" in result.stdout
    assert "Exact rule in scene 2" in result.stdout
    assert "Blocked until repaired" in result.stdout


async def test_preview_on_resume_pauses_before_automatic_edits(
    tmp_path: Path, planned_book: Book, project: Project
) -> None:
    planned_book.outline.chapters[0].required_phrases.append("WAIT")
    files = create_book(
        tmp_path,
        project.model_copy(update={"book": Book.model_validate(planned_book.model_dump())}),
    )
    graph = StoryGraph()
    with pytest.raises(httpx.HTTPStatusError):
        await Responses(OPENING, SECOND, 503).write(files, graph)
    await Responses(CLEAR).write(files, graph, command="preview")
    assert not graph.chapters
    with open_library(files) as library:
        assert library.preview
        draft = files.get(Draft, library.preview)
        assert draft.revision == 0 and [files.text(item) for item in draft.scenes] == [
            OPENING,
            SECOND,
        ]


async def test_recalled_details_keep_their_order_around_a_semantic_match(
    planned_files: ContentManager,
) -> None:
    from saga.story import Fact

    graph = StoryGraph()
    earlier = "Ada takes a light from Ben."
    later = "I stow my lantern."
    source = "\n\n".join((earlier, "Wide water. " * 230, later, "It is amber."))
    memory = MEMORY.model_copy(
        update={
            "facts": [
                Fact(
                    scene=1,
                    paragraph=1,
                    subject="Ada",
                    target="Ben",
                    kind="possession",
                    detail="Takes it.",
                )
            ]
        }
    )
    await Responses(source, SECOND, CLEAR, memory).write(planned_files, graph)
    future = Responses("Rope.\nLantern.", "Dawn.\nLand.", CLEAR)
    await future.write(planned_files, graph, command="preview")
    for prompt in future.prompts:
        assert prompt.count(earlier) == prompt.count(later) == 1
        assert prompt.index(earlier) < prompt.index(later)
        assert "Wide water." not in prompt


async def test_selected_passage_and_overlapping_ending_are_shown_once(
    planned_files: ContentManager,
) -> None:
    from saga.memory import manuscript_context
    from saga.story import Reference

    graph = StoryGraph()
    ending = "I stow my lantern."
    scene = "\n\n".join(
        ("Wide water. " * 230, "I light a match.", ending, "Its wick smokes. " * 45)
    )
    await Responses(OPENING, scene, CLEAR, MEMORY).write(planned_files, graph)
    context = manuscript_context(
        planned_files,
        graph.chapters,
        [Reference(number=1, scene=2, similarity=0.8, paragraph=3)],
        {"Ada"},
    )
    assert context.count(ending) == 1
    assert context.endswith(scene[-1500:])


async def test_alternate_ending_uses_the_branch_plan_without_the_original_premise(
    planned_files: ContentManager, project: Project, tmp_path: Path
) -> None:
    from uuid import uuid4

    from saga.branch import create_branch
    from saga.content import decode
    from saga.library import approve

    source = StoryGraph()
    await Responses(OPENING, SECOND, MISS).write(planned_files, source, command="preview")
    await Responses(MEMORY).write(planned_files, source, command="accept")
    child = ContentManager(tmp_path / "fork")
    with open_library(planned_files) as library:
        create_branch(library, child, 1)
    plan = decode(Book, child.read("book.json"))
    chapter = plan.outline.chapters[1]
    assert isinstance(chapter, SceneChapter)
    turn = "Ben chooses to stay on the Pier."
    chapter.scenes[1] = chapter.scenes[1].model_copy(update={"turn": turn})
    child.path("book.json").write_bytes(plan.encode())
    approve(child, project.model_copy(update={"book": plan, "identity": str(uuid4())}))
    graph = StoryGraph()
    author = Responses("The rope snaps.\nI shout.", "Ben nods.\nHe stays.", CLEAR)
    await author.write(child, graph, command="preview")
    assert len(author.prompts) == 3
    assert all(plan.premise not in prompt for prompt in author.prompts)
    assert turn in author.prompts[1] and turn in author.prompts[2]
    assert (
        graph.chapters[0].author_approved and graph.chapters[0].review == source.chapters[0].review
    )
    await Responses(MEMORY).write(child, graph, command="accept")
    assert child.read("chapters/001.md") == planned_files.read("chapters/001.md")
    assert not planned_files.path("chapters/002.md").exists()
    assert len(graph.chapters) == 2


async def test_strict_redraft_cannot_reintroduce_rejected_text_through_review(
    tmp_path: Path, planned_book: Book, project: Project
) -> None:
    from saga.draft import Revision

    book = planned_book.model_copy(update={"quality": "strict"})
    files = create_book(tmp_path, project.model_copy(update={"book": book}))
    graph = StoryGraph()
    rejected = "The vanished captain steals the coin."
    issue = Finding(scene=2, paragraph=1, blocking=True, repair=f'Remove "{rejected}"')
    await Responses(
        OPENING, rejected + "\nThe sail fills.", CLEAR.model_copy(update={"issues": [issue]})
    ).write(files, graph, command="preview")
    note = Revision(scene=2, repair="Let me decline the payment.", redraft=True)
    draft = Responses(SECOND, CLEAR)
    await draft.write(files, graph, command="revise", note=note)
    assert all(rejected not in prompt and note.repair in prompt for prompt in draft.prompts)
    await Responses(MEMORY).write(files, graph, command="accept")
    assert files.text(graph.chapters[0].scenes[1]) == SECOND


async def test_clear_third_person_drift_pauses_for_author_even_if_model_agrees(
    tmp_path: Path, planned_book: Book, project: Project
) -> None:
    outline = planned_book.outline.model_copy(
        update={"style": "Quiet close third-person limited, past tense."}
    )
    book = planned_book.model_copy(update={"outline": outline})
    files = create_book(tmp_path, project.model_copy(update={"book": book}))
    spoken = '“I found it,” Ben said. “I need a ride.”\n"I know," Ada replied.'
    narration = "I walked down to the pier.\n\nI let the boat drift."
    replies = Responses(spoken, narration, CLEAR)
    graph = StoryGraph()
    with pytest.raises(ValueError, match="awaits the author"):
        await replies.write(files, graph)
    assert not graph.chapters and len(replies.prompts) == 3
    with open_library(files) as lib:
        assert lib.preview
        draft = files.get(Draft, lib.preview)
        assert draft.review
        (finding,) = lib.assessment(1, draft.review).issues
        assert (finding.scene, finding.paragraph, finding.blocking) == (2, 1, True)
        assert "third person" in finding.repair
    await Responses(MEMORY).write(files, graph, command="accept")
    assert files.text(graph.chapters[0].scenes[1]) == narration
    assert graph.chapters[0].author_approved and graph.chapters[0].review.issues == [finding]


@pytest.mark.parametrize(
    "voice",
    [
        "First person",
        "First and third person",
        "Third person with first-person letters",
        "Quiet realism",
    ],
)
async def test_mixed_or_unspecified_voice_does_not_infer_a_third_person_rule(
    tmp_path: Path, planned_book: Book, project: Project, voice: str
) -> None:
    outline = planned_book.outline.model_copy(update={"style": voice})
    book = planned_book.model_copy(update={"outline": outline})
    files = create_book(tmp_path, project.model_copy(update={"book": book}))
    graph = StoryGraph()
    await Responses("I stop.\nI turn.", SECOND, CLEAR, MEMORY).write(files, graph)
    assert not graph.chapters[0].review.issues
