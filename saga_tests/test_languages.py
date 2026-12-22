import sys
from pathlib import Path

import httpx
import pytest

from saga.__main__ import arguments
from saga.cli import bootstrap
from saga.config.settings import Services
from saga.content import ContentManager, decode
from saga.desktop.books import snapshot
from saga.draft import Draft
from saga.editing import rename
from saga.library import manuscript, open_library
from saga.model import Model
from saga.names import mentions
from saga.service import graph_driver, write
from saga.story import (
    Account,
    Book,
    Entity,
    Fact,
    Outline,
    Project,
    Publication,
    Review,
    SceneBrief,
    SceneChapter,
    ScenePlan,
    checksum,
)

from .conftest import create_book
from .examples import PLAN, REVIEW, SECOND, Responses, StoryGraph
from .test_cli import invoke
from .test_scenes import CLEAR

SENTENCE = "美咲は駅で太郎に鍵を渡した。"


@pytest.fixture
def japanese() -> Book:
    scene = SceneBrief(
        viewpoint="美咲", place="駅", start="朝", action=SENTENCE, turn="太郎は帰った。"
    )
    outline = Outline(
        title="鍵",
        style="日本語",
        setting="東京",
        entities=[
            Entity(name="美咲", kind="character", description="駅員"),
            Entity(name="太郎", kind="character", description="乗客"),
            Entity(name="駅", kind="place", description="終点"),
            Entity(name="鍵", kind="object", description="古い鍵"),
        ],
        viewpoints=["美咲"],
        chapters=[SceneChapter(title="旅", scenes=[scene, scene])],
    )
    return Book(
        premise=SENTENCE,
        outline=outline,
        scenes_per_chapter=2,
        target_words=40,
        length_unit="characters",
        revision_limit=1,
        quality="author",
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("美咲は駅で太郎に鍵を渡した。", ["駅", "美咲", "鍵", "太郎"]),
        ("「美咲」と美咲が咲を呼んだ。", ["咲", "美咲"]),
        ("東京駅と鍵盤", []),
        ("ミアがひかりを見た。", ["ミア", "ひかり"]),
        ("我和小明去了北京。", ["北京", "小明"]),
        ("วันนี้สมชายไปตลาด", ["สมชาย"]),
        ("MiaはJoséと会った。", ["Mia", "José"]),
        ("Miami xMia Mia2 Joséphine", []),
        ("美咲とA+BはMiaを見た。", ["美咲", "Mia", "A+B"]),
    ],
)
def test_mentions_follow_catalog_order(text: str, expected: list[str]) -> None:
    names = [
        "駅",
        "咲",
        "美咲",
        "鍵",
        "太郎",
        "ミア",
        "ひかり",
        "北京",
        "小明",
        "สมชาย",
        "Mia",
        "José",
        "A+B",
    ]
    assert mentions(names, text, "script") == expected


def test_rename_respects_longer_names_and_particles(japanese: Book) -> None:
    data = japanese.model_dump()
    data["outline"]["entities"].append(dict(name="咲", kind="character", description="妹"))
    data["premise"] = "咲は美咲に会った。咲の鍵。"
    for change in rename(data, "咲", "葵"):
        change.apply(data)
    assert Book.model_validate(data).premise == "葵は美咲に会った。葵の鍵。"
    for change in rename(data, "美咲", "Mia"):
        change.apply(data)
    plan = Book.model_validate(data)
    assert plan.outline.viewpoints == ["Mia"]
    assert plan.premise == "葵はMiaに会った。葵の鍵。"
    assert plan.outline.chapters[0].beat.count("Miaは") == 2


@pytest.fixture
def provider() -> Responses:
    prose = SENTENCE + "\n\n帰る。"
    fact = Fact(
        scene=1, subject="美咲", target="鍵", kind="possession", detail="鍵を渡した。", paragraph=1
    )
    account = Account(events=[SENTENCE, SENTENCE], facts=[fact])
    return Responses(prose, prose, CLEAR, account)


async def test_japanese_graph_edges(
    japanese: Book,
    provider: Responses,
    project: Project,
    tmp_path: Path,
    pytestconfig: pytest.Config,
) -> None:
    from saga.desktop.managed import ManagedGraph
    from saga.desktop.profiles import Shelf

    runtime: Path | None = pytestconfig.getoption("--managed-runtime")
    if not runtime:
        pytest.skip("Needs --managed-runtime for a private Neo4j store")
    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    profile = shelf.bind(shelf.new_path(), Services(model="writer"))
    settings = profile.services
    files = create_book(
        tmp_path, project.model_copy(update={"book": japanese, "services": settings.binding})
    )
    server = ManagedGraph(shelf, runtime)
    try:
        server.open(profile, create=True)
        async with (
            graph_driver(settings) as driver,
            httpx.AsyncClient(transport=httpx.MockTransport(provider.respond)) as client,
        ):
            await write(files, Model(settings, client), driver, "generate", print)
            links = await driver.execute_query(
                "MATCH (s:Scene)-[:MENTIONS]->(e:Entity) RETURN s.number, e.name",
                database_=settings.neo4j_database,
            )
            assert sorted(tuple(row) for row in links.records) == sorted(
                (scene, name) for scene in (1, 2) for name in japanese.outline.names()
            )
            facts = await driver.execute_query(
                "MATCH (a:Entity)-[f:FACT]->(b:Entity) RETURN a.name, b.name, f.scene, f.paragraph",
                database_=settings.neo4j_database,
            )
            assert [tuple(row) for row in facts.records] == [("美咲", "鍵", 1, 1)]
    finally:
        server.close()


async def test_character_targets_reach_prose_and_progress(
    provider: Responses,
    japanese: Book,
    project: Project,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert japanese.measure("　か\u3099。 \n") == 2
    args = [
        "saga",
        "bootstrap",
        "-p",
        "test",
        "--chapters",
        "1",
        "--scenes",
        "2",
        "--characters",
        "40",
        SENTENCE,
    ]
    monkeypatch.setattr(sys, "argv", args)
    proposal = ContentManager(tmp_path / "test")
    replies = Responses(japanese.outline)
    async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
        await bootstrap(proposal, arguments(), Model(Services(model="writer"), client))
    assert "40 characters" in replies.prompts[0]
    assert decode(Book, proposal.read("book.json")) == japanese
    assert invoke(*args[1:], "--words", "50").returncode == 2

    files = create_book(tmp_path, project.model_copy(update={"book": japanese}))
    graph = StoryGraph()
    await provider.write(files, graph)
    assert "20 characters" in provider.prompts[0] and "23 characters" in provider.prompts[1]
    assert "美咲, 太郎, 駅, 鍵" in provider.prompts[-1]
    chapter = graph.chapters[0]
    assert chapter.mention_rule == "script" and chapter.mentions == [japanese.outline.names()] * 2
    assert [(fact.subject, fact.target) for fact in chapter.review.facts] == [("美咲", "鍵")]
    assert "34/40 characters" in invoke("status", "-p", str(files.root)).stdout
    with open_library(files) as library:
        assert library.accepted == [chapter]
        assert library.export().read_text().count(SENTENCE) == 2


def test_old_pending_and_accepted_chapters_use_exact_original_mentions(
    japanese: Book, project: Project, tmp_path: Path
) -> None:
    project = project.model_copy(update={"book": japanese})
    files = create_book(tmp_path, project)
    chapter = japanese.outline.chapters[0]
    assert isinstance(chapter, SceneChapter)
    scenes = [SENTENCE] * 2
    original = Publication(
        project=project.digest,
        number=1,
        previous=None,
        plan=files.put(ScenePlan(scenes=list(chapter.scenes))),
        scenes=[files.put(t) for t in scenes],
        mentions=[[], []],
        revision=0,
        manuscript=checksum(manuscript(japanese, 1, scenes)),
        review=Review(issues=[], events=scenes, facts=[], coverage=[1] * 4, transitions=[True]),
        viewpoints=["美咲"] * 2,
        scene_embeddings=[],
    )
    assert b"mention_rule" not in original.encode()
    with files.lock(), open_library(files, writable=True) as library:
        for wrong in ({"mention_rule": "script"}, {"mentions": [["美咲"], []]}):
            with pytest.raises(ValueError, match="Entity mentions"):
                library.stage(original.model_copy(update=wrong))
        library.stage(original)
    with files.lock(), open_library(files, writable=True) as library:
        assert library.pending and library.pending.digest == original.digest
        library.accept(library.pending)
    with open_library(files) as library:
        assert library.previous == original.digest


def test_held_review_retains_legacy_fact_evidence(project: Project, tmp_path: Path) -> None:
    data = project.book.model_dump()
    data["outline"]["entities"].append(dict(name="Ben Lee", kind="character", description="Pilot"))
    book = Book.model_validate(data)
    project = project.model_copy(update={"book": book})
    files = create_book(tmp_path, project)
    prose = "Ben Lee offered Ada a coin."
    assert book.outline.mentions(prose) == ["Ada", "Ben Lee"]
    draft = Draft(
        project=project.digest,
        number=1,
        plan=files.put(PLAN),
        review=files.put(REVIEW),
        scenes=[files.put(prose), files.put(SECOND)],
    )
    with files.lock(), open_library(files, writable=True) as library:
        library.save_preview(files.put(draft))
    held = snapshot(files.root).held
    assert held and held.review == REVIEW
    assert invoke("status", "-p", str(files.root), "--draft").returncode == 0
    with open_library(files) as library:
        with pytest.raises(ValueError, match="Both names"):
            draft.model_copy(update={"mention_rule": "script"}).checked_review(
                library, PLAN, [prose, SECOND]
            )
