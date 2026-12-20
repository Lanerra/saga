from pathlib import Path

import pytest
from pydantic import ValidationError

from saga.content import ContentManager, decode
from saga.library import open_library
from saga.memory import changes, current
from saga.story import Book, Chapter, Fact, Finding, Project, Requirement

from .conftest import create_book
from .evaluate import STORIES, atlas, bell, calendar_mentions, rounds
from .examples import FIRST, PLAN, REVIEW, SECOND, Responses, StoryGraph
from .test_cli import invoke


def test_evidence_must_refer_to_an_existing_paragraph(book: Book) -> None:
    for paragraph in [-1, 3]:
        review = REVIEW.model_copy(update={"coverage": [paragraph]})
        with pytest.raises(ValueError, match="missing paragraph"):
            review.checked(book, 1, PLAN, [FIRST, SECOND])
    invalid = REVIEW.facts[0].model_copy(update={"paragraph": 2})
    with pytest.raises(ValueError, match="Fact needs a paragraph"):
        REVIEW.model_copy(update={"facts": [invalid]}).checked(book, 1, PLAN, [FIRST, SECOND])
    with pytest.raises(ValueError, match="every required"):
        REVIEW.model_copy(update={"coverage": []}).checked(book, 1, PLAN, [FIRST, SECOND])


def test_outcome_order_and_exact_phrases_are_binding(book: Book) -> None:
    chapter = book.outline.chapters[0]
    assert isinstance(chapter, Chapter)
    chapter.requirements.append(Requirement(scene=1, outcome="Keep the fare."))
    with pytest.raises(ValidationError, match="final scene"):
        Book.model_validate(book.model_dump())
    chapter.requirements.append(Requirement(scene=2, outcome="Return the fare."))
    chapter.required_phrases.append("WREN-63")
    chapter.forbidden_phrases.append("Wren")
    with pytest.raises(ValidationError, match="forbidden phrase"):
        Book.model_validate(book.model_dump())
    chapter.forbidden_phrases[:] = ["coin"]
    review = REVIEW.model_copy(update={"coverage": [1, 2]})
    result = review.checked(book, 1, PLAN, [FIRST.upper() + " Ada Ben", SECOND + " wren-63"])
    assert [(item.scene, item.blocking) for item in result.issues] == [(2, True), (1, True)]
    assert result.blocked(book)
    assert not review.checked(book, 1, PLAN, ["Ada meets Ben.", SECOND + " WREN-63"]).issues


async def test_ordered_clues_are_checked_in_the_assigned_scene(
    tmp_path: Path, project: Project
) -> None:
    chapter = project.book.outline.chapters[0]
    assert isinstance(chapter, Chapter)
    chapter.requirements.extend(
        [
            Requirement(
                scene=1,
                outcome="Name the clue before the discovery.",
                phrases_in_order=["LOOK BELOW", "floorboard"],
            ),
            Requirement(scene=2, outcome=chapter.beat),
        ]
    )
    review = REVIEW.model_copy(update={"coverage": [1, 2]})
    corrected = FIRST + " LOOK BELOW. A floorboard."
    for failed in (FIRST, FIRST + " Look below. A floorboard.", "A floorboard. " + corrected):
        result = review.checked(
            project.book, 1, PLAN, [failed, SECOND + " LOOK BELOW. A floorboard."]
        )
        assert [(issue.scene, issue.blocking) for issue in result.issues] == [(1, True)]
        assert result.checked(project.book, 1, PLAN, [failed, SECOND]) == result
    files = create_book(tmp_path, Project.model_validate(project.model_dump()))
    graph = StoryGraph()
    responses = Responses(PLAN, FIRST, SECOND, review, corrected, review)
    await responses.write(files, graph)
    assert all("LOOK BELOW" in responses.prompts[index] for index in (0, 1, 3, 4, 5))
    assert "LOOK BELOW" not in responses.prompts[2]
    assert graph.chapters[0].revision == 1
    assert [files.text(item) for item in graph.chapters[0].scenes] == [corrected, SECOND]


def test_impossible_scene_phrases_fail_before_drafting(book: Book) -> None:
    with pytest.raises(ValidationError, match="first appearance"):
        Requirement(scene=2, outcome="Find it.", phrases_in_order=["a blue box", "box"])
    chapter = book.outline.chapters[0]
    assert isinstance(chapter, Chapter)
    chapter.requirements.append(
        Requirement(scene=2, outcome="Find it.", phrases_in_order=["a blue box"])
    )
    chapter.forbidden_phrases.append("BLUE")
    with pytest.raises(ValidationError, match="forbidden phrase"):
        Book.model_validate(book.model_dump())


async def test_unseen_or_partial_evidence_forces_targeted_repair(
    tmp_path: Path, project: Project
) -> None:
    chapter = project.book.outline.chapters[0]
    assert isinstance(chapter, Chapter)
    chapter.requirements.extend(
        [
            Requirement(scene=1, outcome="Offer the fare."),
            Requirement(scene=2, outcome="Decline the fare and take the helm."),
        ]
    )
    files = create_book(tmp_path, Project.model_validate(project.model_dump()))
    graph = StoryGraph()
    failed = REVIEW.model_copy(update={"coverage": [1, 0]})
    final = REVIEW.model_copy(update={"coverage": [1, 2]})
    script = Responses(PLAN, FIRST, SECOND, failed, "Keep it.\n\nI take the helm.", final)
    await script.write(files, graph)
    assert "Offer the fare." in script.prompts[1] and "take the helm" not in script.prompts[1]
    assert all("take the helm" in script.prompts[i] for i in (2, 3, 4, 5))
    assert graph.chapters[0].revision == 1 and graph.chapters[0].review == final
    assert files.text(graph.chapters[0].scenes[0]) == FIRST


async def test_scene_prompts_keep_outcomes_and_literal_checks_separate(
    tmp_path: Path, project: Project
) -> None:
    chapter = project.book.outline.chapters[0]
    assert isinstance(chapter, Chapter)
    chapter.requirements.extend(
        [
            Requirement(scene=1, outcome="Offer the fare."),
            Requirement(scene=2, outcome="Promise to cross tomorrow."),
        ]
    )
    chapter.forbidden_phrases.append("secret passenger")
    files = create_book(tmp_path, Project.model_validate(project.model_dump()))
    script = Responses(PLAN, FIRST, SECOND, REVIEW.model_copy(update={"coverage": [1, 2]}))
    await script.write(files, StoryGraph())
    plan, opening, ending, review = script.prompts
    assert "Scene 2 must show — Promise to cross tomorrow." in plan
    assert "Promise to cross tomorrow." not in opening
    assert "Promise to cross tomorrow." in ending
    assert "In scene 2 only — Promise to cross tomorrow." in review
    assert all("secret passenger" in prompt for prompt in (plan, opening, ending))
    assert "secret passenger" not in review
    for prompt in (opening, ending):
        assert prompt.index("Use only prose paragraphs") < prompt.index(project.book.outline.style)


async def test_character_history_and_retrieval_are_traceable_offline(
    semantic_files: ContentManager,
) -> None:
    files = semantic_files
    graph = StoryGraph()
    time = Fact(
        scene=1, paragraph=1, kind="time", subject="Ada", target="Ada", detail="It is dawn."
    )
    injury = Fact(
        scene=1, paragraph=1, kind="condition", subject="Ada", target="Ada", detail="A cut hand."
    )
    healed = injury.model_copy(update={"detail": "The cut closed."})
    start = REVIEW.model_copy(update={"facts": [time, injury]})
    end = REVIEW.model_copy(update={"facts": [healed]})
    script = Responses(
        PLAN, "At dawn I cut my hand.", SECOND, start, PLAN, "The cut closed.", SECOND, end
    )
    await script.write(files, graph, 2)
    assert all("A cut hand." in prompt and "It is dawn." in prompt for prompt in script.prompts[4:])
    with open_library(files) as library:
        assert [item.fact for item in changes(library.accepted)] == [time, injury, healed]
        assert [item.fact for item in current(library.accepted)] == [time, healed]
    Path("saga.env").write_text("SAGA_UNUSED=unreadable\n")
    cast = invoke("status", "-p", str(files.root), "--character", "Ada")
    assert cast.returncode == 0 and "Chapter 1, scene 1, paragraph 1" in cast.stdout
    latest, history = cast.stdout.split("History")
    assert "A cut hand." not in latest and "The cut closed." in latest
    assert "At dawn I cut my hand." in history and "A cut hand." in history
    reason = invoke("status", "-p", str(files.root), "--chapter", "2", "--explain")
    assert "previous ending" in reason.stdout and "Neo4j similarity 0.8000" in reason.stdout
    sources = reason.stdout.split("Selected memories in retrieval order")[1]
    assert "At dawn I cut my hand." in sources and "The cut closed." not in sources
    assert invoke("status", "-p", str(files.root), "--character", "Pier").returncode == 1


async def test_manual_revision_always_returns_control_to_author(
    tmp_path: Path, project: Project
) -> None:
    book = project.book.model_copy(update={"revision_limit": 5})
    files = create_book(tmp_path, project.model_copy(update={"book": book}))
    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph, command="preview")
    suggestions = REVIEW.model_copy(update={"issues": [Finding(scene=1, repair="Check rhythm.")]})
    await Responses("I wave.", suggestions).write(
        files, graph, command="revise", note=Finding(scene=2, repair="Wave.")
    )
    assert not graph.chapters
    await Responses().write(files, graph, command="accept")
    assert graph.chapters[0].author_approved and graph.chapters[0].revision == 1
    assert files.text(graph.chapters[0].scenes[0]) == FIRST


def test_narrative_markers_reject_missing_payoffs_and_early_disclosure() -> None:
    for case in ("rounds", "bell", "atlas"):
        assert decode(Book, (STORIES / f"{case}.json").read_bytes()).quality == "author"
    scenes = [
        ["Orange WREN-63 in a tea chest."],
        ["Bread."],
        ["Gear then bell."],
        ["Film and laughter."],
        ["An orange WREN-63 in a tea chest. She fastened the vest."],
    ]
    failed = rounds(scenes)
    assert failed["jacket callback"] and not failed["fit then row then land"]
    scenes[-1][0] += " She rowed to shore."
    assert all(rounds(scenes).values())
    mystery = [
        ["I had a bandaged hand.", "I read LOOK BELOW."],
        [
            "Oren listened as I said LOOK BELOW. A floorboard.",
            "I found the key in my right hand. I unlocked the bell.",
        ],
    ]
    assert all(bell(mystery).values())
    mystery[0][1] += " I told Oren about the floorboard."
    mystery[1][1] = "Mara took the key with my left hand."
    broken = bell(mystery)
    assert sum(broken.values()) == 2


def test_long_form_check_distinguishes_narration_from_dialogue() -> None:
    scenes = [
        ["I pin last month's chart.", "I see the harbor.", "I ask Elder."],
        ["I drive the road to the headland.", "I open my journal.", "I use dividers."],
        ["I return to the office.", "I dip my pen.", "I find the ocean blank."],
    ]
    assert all(atlas(scenes).values())
    scenes[0][2] = "Maren asks Elder. “I was here in March.”\n\nThree weeks ago."
    scenes[2][2] = "I finish my best map."
    assert sum(atlas(scenes).values()) == len(atlas(scenes)) - 2
    assert calendar_mentions(scenes) == [
        {"chapter": 1, "scene": 3, "paragraph": 1, "text": "March"},
        {"chapter": 1, "scene": 3, "paragraph": 2, "text": "Three weeks ago"},
    ]


def test_controlled_books_exercise_the_same_scene_contract_as_bootstrap() -> None:
    from saga.story import SceneChapter

    for name in ("rounds", "bell", "atlas"):
        book = decode(Book, (STORIES / f"{name}.json").read_bytes())
        assert all(isinstance(chapter, SceneChapter) for chapter in book.outline.chapters)
    river = decode(Book, (STORIES / "rounds.json").read_bytes())
    ending = river.outline.chapters[-1].model_dump_json().lower()
    for secret in ("wren-63", "orange", "tea chest"):
        assert secret not in ending and secret not in river.premise.lower()
    lighthouse = decode(Book, (STORIES / "bell.json").read_bytes())
    assert lighthouse.outline.chapters[1].goals(2)[0].phrases_in_order == [
        "Oren",
        "LOOK BELOW",
        "floorboard",
    ]
