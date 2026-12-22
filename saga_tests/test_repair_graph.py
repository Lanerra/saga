import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from neo4j import AsyncDriver, AsyncManagedTransaction

from saga.branch import create_branch
from saga.config.settings import Services
from saga.content import ContentManager, decode
from saga.desktop.managed import ManagedGraph
from saga.desktop.profiles import Shelf
from saga.graph import Neo4jGraph
from saga.library import approve, manuscript, open_library
from saga.model import Model
from saga.repair import check, repair, staging
from saga.service import graph_driver, write
from saga.story import (
    Account,
    Book,
    Fact,
    Project,
    Publication,
    Reference,
    Review,
    SceneChapter,
    ScenePlan,
    checksum,
)

from .conftest import create_book
from .examples import FIRST, PLAN, REVIEW, SECOND, Responses, StoryGraph
from .test_graph import publication
from .test_languages import SENTENCE
from .test_languages import japanese as japanese
from .test_scenes import CLEAR


@pytest.fixture
async def destination_graph(
    tmp_path: Path, pytestconfig: pytest.Config
) -> AsyncIterator[tuple[Services, AsyncDriver]]:
    runtime: Path | None = pytestconfig.getoption("--managed-runtime")
    if not runtime:
        pytest.skip("Needs --managed-runtime for a private Neo4j store")
    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    profile = shelf.bind(
        shelf.new_path(),
        Services(
            model="writer",
            embedding_model="example",
            embedding_url="http://localhost:11434",
            dimensions=2,
        ),
    )
    server = ManagedGraph(shelf, runtime)
    try:
        server.open(profile, create=True)
        async with graph_driver(profile.services) as driver:
            yield profile.services, driver
    finally:
        server.close()


async def test_graph_copy_rejects_corrupt_nodes_and_edges(
    project: Project, destination_graph: tuple[Services, AsyncDriver]
) -> None:
    settings, driver = destination_graph
    project = project.model_copy(update={"dimensions": 2, "services": settings.binding})
    first = publication(project, 1, None)
    second = publication(project, 2, first.digest)
    fact = Fact(
        scene=1,
        subject="Ben",
        target="Ada",
        detail="Ben found Ada.",
        kind="relationship",
        paragraph=1,
    )
    second = second.model_copy(
        update={
            "review": second.review.model_copy(update={"facts": [fact, fact]}),
            "viewpoints": ["Ada", "Ben"],
            "embedding": [],
            "scene_embeddings": [[0.5, 0.1], [0.0, 1.0]],
        }
    )
    chapters = [first, second]
    graph = Neo4jGraph(driver, settings.neo4j_database, project)
    with pytest.raises(ValueError, match="constraints"):
        await graph.verify_copy([])
    await graph.open([], None)
    for chapter in chapters:
        await graph.publish(chapter)
    await graph.verify_copy(chapters)
    with pytest.raises(ValueError, match="history"):
        await graph.verify_copy([second])

    async def check_mutation(transaction: AsyncManagedTransaction, query: str) -> None:
        await transaction.run(query)
        await graph._verify_copy(transaction, chapters)
        raise AssertionError("Corruption escaped verification")

    async with driver.session(database=graph.database) as session:
        for query, message in [
            ("MATCH (o:SagaGraphOwner) SET o.digest = 'other'", "SagaGraphOwner"),
            ("MATCH (c:Chapter {number:2}) REMOVE c.previous", "Chapter"),
            ("MATCH (c:Chapter {number:1}) SET c.embedding = [1, 0]", "Chapter"),
            ("MATCH (s:Scene {chapter:2}) SET s.source = 'other'", "Scene"),
            ("MATCH (s:Scene {chapter:2}) SET s.embedding = [0.5, 0.7]", "Scene"),
            ("MATCH (n:Entity {name:'Ben'}) SET n.kind = 'place'", "Entity"),
            ("CREATE (:Unexpected)", "Unexpected node"),
            ("MATCH ()-[r:HAS_SCENE]->() DELETE r", "Missing relationship"),
            ("MATCH ()-[r:MENTIONS]->() DELETE r", "Missing relationship"),
            (
                "MATCH (a)-[r:MENTIONS]->(b) CREATE (a)-[d:MENTIONS]->(b) SET d = r",
                "relationship differs",
            ),
            ("MATCH ()-[r:FACT]->() SET r.paragraph = 4", "relationship differs"),
            (
                "MATCH (a)-[r:FACT]->(b) CREATE (b)-[d:FACT]->(a) SET d = r DELETE r",
                "relationship differs",
            ),
            ("MATCH ()-[r:FACT {position:2}]->() DELETE r", "Missing relationship"),
        ]:
            with pytest.raises(ValueError, match=message):
                await session.execute_write(check_mutation, query)
    await graph.verify_copy(chapters)


async def test_forced_quick_copy_reuses_embeddings_without_model_requests(
    project: Project, tmp_path: Path, destination_graph: tuple[Services, AsyncDriver]
) -> None:

    settings, driver = destination_graph
    original = settings.model_copy(update={"neo4j_uri": "bolt://127.0.0.1:1"})
    project = project.model_copy(update={"dimensions": 2, "services": original.binding})
    source = create_book(tmp_path, project)
    destination = ContentManager(tmp_path / "repaired")
    history = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW, PLAN, "Ben meets Ada.", "Dawn.", REVIEW).write(
        source, history, limit=2
    )
    assert check(source).affected == ()
    offline = Responses()
    async with httpx.AsyncClient(transport=httpx.MockTransport(offline.respond)) as client:
        await repair(
            source,
            destination,
            original,
            Model(settings, client),
            driver,
            print,
            full=False,
            force=True,
        )
    assert offline.embedded == [] and offline.prompts == []
    with open_library(source) as before, open_library(destination) as after:
        assert before.accepted == history.chapters
        assert after.project.identity != before.project.identity
        assert after.project.services == settings.binding
        assert len(after.accepted) == 2
        for old, new in zip(before.accepted, after.accepted, strict=True):
            assert old.scene_embeddings and old.scene_embeddings == new.scene_embeddings
            assert old.review == new.review
            assert old.scenes == new.scenes
            assert old.manuscript == new.manuscript
        graph = Neo4jGraph(driver, settings.neo4j_database, after.project)
        await graph.verify_copy(after.accepted)
        hits = await graph.recall(3, ["Ben"], [0.1, 0.2], 2)
        assert [hit.number for hit in hits] == [2, 1]
        assert all(hit.similarity == pytest.approx(1.0) for hit in hits)


def japanese_branch(
    japanese: Book, project: Project, tmp_path: Path, original: Services
) -> ContentManager:
    outline = japanese.outline.model_copy(update={"chapters": japanese.outline.chapters * 4})
    book = japanese.model_copy(update={"outline": outline, "target_words": 160})
    project = project.model_copy(
        update={"book": book, "dimensions": 2, "services": original.binding}
    )
    parent = create_book(tmp_path, project)
    source = ContentManager(tmp_path / "branch")
    chapter = outline.chapters[0]
    assert isinstance(chapter, SceneChapter)
    prose = [SENTENCE, "太郎は帰った。"]
    with parent.lock(), open_library(parent, writable=True) as library:
        first = Publication(
            project=project.digest,
            number=1,
            previous=None,
            manuscript=checksum(manuscript(book, 1, prose)),
            plan=parent.put(ScenePlan(scenes=list(chapter.scenes))),
            scenes=[parent.put(text) for text in prose],
            mentions=[[], []],
            revision=1,
            author_approved=True,
            viewpoints=["美咲"] * 2,
            scene_embeddings=[[1.0, 0.0], [0.0, 1.0]],
            review=Review(issues=[], events=prose, facts=[], coverage=[1] * 4, transitions=[True]),
        )
        library.stage(first)
        library.accept(first)
        create_branch(library, source, 1)
    branch = decode(Book, source.read("book.json"))
    with source.lock():
        approve(source, project.model_copy(update={"identity": str(uuid4()), "book": branch}))
    with source.lock(), open_library(source, writable=True) as library:
        for item in [first.plan, *first.scenes]:
            source.put(parent.text(item))
        for number in (1, 2, 3):
            entry = first.model_copy(
                update={
                    "project": library.project.digest,
                    "number": number,
                    "previous": library.previous,
                    "manuscript": checksum(manuscript(book, number, prose)),
                    "references": [Reference(number=number - 1, scene=1, similarity=None)]
                    if number > 1
                    else [],
                }
            )
            if number == 3:
                entry = entry.model_copy(
                    update={"mention_rule": "script", "mentions": [outline.names(), ["太郎"]]}
                )
            library.stage(entry)
            library.accept(entry)
    return source


async def test_full_japanese_repair_resumes_extraction_and_publication(
    japanese: Book,
    project: Project,
    tmp_path: Path,
    destination_graph: tuple[Services, AsyncDriver],
) -> None:
    settings, driver = destination_graph
    original = settings.model_copy(update={"neo4j_uri": "bolt://127.0.0.1:1"})
    source = japanese_branch(japanese, project, tmp_path, original)
    destination = ContentManager(tmp_path / "copy")
    stage = ContentManager(staging(destination.root))
    before = {p: p.read_bytes() for p in source.root.rglob("*") if p.is_file()}
    report = check(source)
    assert (report.affected, report.missing, report.scenes) == ((1, 2), 10, 6)
    fact = Fact(
        scene=1, subject="美咲", target="鍵", kind="possession", paragraph=1, detail="鍵を渡した。"
    )
    account = Account(events=["別の要約", "別の要約"], facts=[fact])
    invalid = account.model_copy(update={"facts": [fact.model_copy(update={"paragraph": 99})]})
    replies = Responses(account, invalid, account)
    async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
        model = Model(settings, client)
        with pytest.raises(ValueError, match="paragraph"):
            await repair(source, destination, original, model, driver, print, full=True)
        assert not destination.root.exists() and stage.path("repair/001.json").exists()
        assert not stage.path("repair/002.json").exists()
        with pytest.raises(ValueError, match="unfinished repair"):
            await repair(source, destination, original, model, driver, print, full=True, force=True)

        def interrupt(message: str) -> None:
            if message.startswith("Restoring chapter 2 "):
                with closing(sqlite3.connect(stage.path("saga.sqlite"))) as connection:
                    connection.execute("""CREATE TRIGGER stop BEFORE UPDATE ON publication
                        BEGIN SELECT RAISE(ABORT,'power loss'); END""")

        with pytest.raises(sqlite3.IntegrityError, match="power loss"):
            await repair(source, destination, original, model, driver, interrupt, full=True)
        assert not destination.root.exists()
        with pytest.raises(ValueError, match="Incomplete repair"):
            check(stage)
        with closing(sqlite3.connect(stage.path("saga.sqlite"))) as connection:
            assert connection.execute(
                "SELECT number,accepted FROM publication ORDER BY number"
            ).fetchall() == [(1, 1), (2, 0)]
            connection.execute("DROP TRIGGER stop")
        await repair(source, destination, original, model, driver, print, full=True)
        assert not replies.responses and len(replies.prompts) == 3 and not replies.embedded
        assert check(destination).affected == () and not stage.root.exists()
        with open_library(destination) as repaired:
            assert repaired.opening[0].review.facts == [fact]
            assert [c.review.facts for c in repaired.accepted] == [[fact], [fact], []]
            assert all(
                c.review.events == [SENTENCE, "太郎は帰った。"]
                and c.scene_embeddings == [[1.0, 0.0], [0.0, 1.0]]
                for c in repaired.accepted
            )
            assert [c.references for c in repaired.accepted] == [
                [],
                [Reference(number=1, scene=1, similarity=None)],
                [Reference(number=2, scene=1, similarity=None)],
            ]
            assert repaired.project.book.branch != decode(Book, source.read("book.json")).branch
        replies.responses.extend([SENTENCE + "\n\n帰る。"] * 2 + [CLEAR, account])
        await write(destination, model, driver, "generate", print)
        with open_library(destination) as continued:
            assert len(continued.accepted) == 4 and continued.export().exists()
            await Neo4jGraph(driver, settings.neo4j_database, continued.project).verify_copy(
                continued.accepted
            )
    assert {p: p.read_bytes() for p in source.root.rglob("*") if p.is_file()} == before
