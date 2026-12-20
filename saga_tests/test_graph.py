from pathlib import Path
from uuid import uuid4

import pytest
from neo4j import AsyncGraphDatabase

from saga.config.settings import Settings
from saga.graph import Neo4jGraph, require_empty_graph
from saga.story import Chapter, Fact, Project, Publication, Review


def publication(project: Project, number: int, previous: str | None) -> Publication:
    review = Review(
        summary=f"News from chapter {number}",
        events=["Fare offered", "Fare returned"],
        facts=[Fact(scene=1, subject="Ben", target="Ada", detail="Ben offered a coin.")],
        issues=[],
    )
    return Publication(
        project=project.digest,
        number=number,
        previous=previous,
        manuscript="a" * 64,
        plan="b" * 64,
        scenes=["c" * 64, "d" * 64],
        mentions=[["Ada", "Ben"], ["Pier"]],
        revision=0,
        review=review,
        embedding=[1.0, 0.0],
    )


async def test_dedicated_graph(pytestconfig: pytest.Config, project: Project) -> None:
    config: Path | None = pytestconfig.getoption("--disposable-neo4j")
    if config is None:
        pytest.skip("Needs --disposable-neo4j and an empty test database")
    assert config.is_absolute() and config.is_file()
    settings = Settings(_env_file=config, model="synthetic")
    assert settings.neo4j_uri and settings.neo4j_uri.startswith("bolt://127.0.0.1:")
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    database = settings.neo4j_database
    outline = project.book.outline
    chapters = [
        *outline.chapters,
        Chapter(title="Return", beat="Ada rows alone."),
        Chapter(title="Night", beat="The moon rises."),
    ]
    book = project.book.model_copy(
        update={"outline": outline.model_copy(update={"chapters": chapters})}
    )
    project = project.model_copy(update={"book": book, "dimensions": 2})
    async with AsyncGraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:

        async def rows(query: str) -> list[list[object]]:
            result = await driver.execute_query(query, database_=database)
            return [record.values() for record in result.records]

        assert await rows("MATCH (n) RETURN count(n)") == [[0]]
        assert await rows("SHOW CONSTRAINTS") == []
        await require_empty_graph(driver, database)
        graph = Neo4jGraph(driver, database, project)
        await graph.open([], None)
        assert await rows("MATCH (n:Entity) RETURN count(n)") == [[3]]
        with pytest.raises(ValueError, match="empty Neo4j"):
            await require_empty_graph(driver, database)
        other = project.model_copy(update={"identity": str(uuid4())})
        with pytest.raises(ValueError, match="ownership"):
            await Neo4jGraph(driver, database, other).open([], None)

        async def recall(
            before: int, names: list[str], vector: list[float], limit: int
        ) -> list[int]:
            return [entry.number for entry in await graph.recall(before, names, vector, limit)]

        first = publication(project, 1, None)
        second = publication(project, 2, first.digest)
        with pytest.raises(ValueError, match="sequence"):
            await graph.publish(second)
        invalid = first.review.facts[0].model_copy(update={"target": "Unknown"})
        bad_review = first.review.model_copy(update={"facts": [invalid]})
        missing = first.model_copy(update={"mentions": [["Ada", "Ben"], ["Missing"]]})
        with pytest.raises(ValueError, match="every named entity"):
            await graph.publish(missing)
        with pytest.raises(ValueError, match="could not be linked"):
            await graph.publish(first.model_copy(update={"review": bad_review}))
        misplaced = first.review.facts[0].model_copy(update={"scene": 2})
        wrong_scene = first.review.model_copy(update={"facts": [misplaced]})
        with pytest.raises(ValueError, match="could not be linked"):
            await graph.publish(first.model_copy(update={"review": wrong_scene}))
        assert await rows("MATCH (n:Chapter) RETURN count(n)") == [[0]]
        assert await rows("MATCH (n:Scene) RETURN count(n)") == [[0]]

        await graph.publish(first)
        await graph.open([], first.digest)
        await graph.publish(first)
        with pytest.raises(ValueError, match="history"):
            await graph.open([], None)
        with pytest.raises(ValueError, match="sequence"):
            await graph.publish(first.model_copy(update={"manuscript": "1" * 64}))
        assert await rows("MATCH (a)-[f:FACT]->(b) RETURN a.name, f.scene, b.name") == [
            ["Ben", 1, "Ada"]
        ]
        second = second.model_copy(
            update={
                "review": second.review.model_copy(update={"facts": []}),
                "embedding": [0.0, 1.0],
                "mentions": [["Ada", "Ben"], ["Ada"]],
            }
        )
        await graph.open([first.digest], second.digest)
        await graph.publish(second)
        assert await rows("MATCH ()-[fact:FACT]->() RETURN count(fact)") == [[1]]
        assert await rows("MATCH ()-[mention:MENTIONS]->() RETURN count(mention)") == [[6]]
        await graph.open([first.digest, second.digest], None)
        assert await recall(2, [], [], 1) == [1]
        assert await recall(3, [], [], 2) == [2]
        assert await recall(3, ["Ben"], [], 2) == [2, 1]
        assert await recall(3, ["Pier"], [], 2) == [2, 1]
        assert await recall(3, [], [1.0, 0.5], 2) == [2, 1]

        third = publication(project, 3, second.digest)
        third = third.model_copy(update={"mentions": [["Ada", "Ben"], []]})
        await graph.publish(third)
        await graph.open([first.digest, second.digest, third.digest], None)
        assert await recall(4, [], [], 3) == [3]
        assert await recall(4, [], [1.0, 0.0], 3) == [3, 1, 2]
        assert await recall(4, [], [0.0, 1.0], 3) == [3, 2, 1]

        fourth = publication(project, 4, third.digest)
        fourth = fourth.model_copy(
            update={"mentions": [[], []], "review": fourth.review.model_copy(update={"facts": []})}
        )
        await graph.publish(fourth)
        assert await recall(5, ["Ada"], [], 3) == [4, 3, 2]
        assert await recall(5, ["Ada", "Pier"], [], 3) == [4, 1, 3]

        fifth = publication(project, 5, fourth.digest)
        update = Fact(
            scene=1,
            subject="Ada",
            target="Ada",
            kind="condition",
            paragraph=2,
            detail="I cut my hand.",
        )
        fifth = fifth.model_copy(
            update={
                "review": fifth.review.model_copy(update={"facts": [update], "coverage": [1]}),
                "mentions": [[], ["Pier"]],
                "embedding": [],
                "viewpoints": ["Ada", "Ben"],
                "scene_embeddings": [[1.0, 0.0], [0.0, 1.0]],
            }
        )
        await graph.publish(fifth)
        assert await rows(
            "MATCH (s:Scene {chapter:5}) RETURN s.source,s.viewpoint,s.embedding ORDER BY s.number"
        ) == [["c" * 64, "Ada", [1.0, 0.0]], ["d" * 64, "Ben", [0.0, 1.0]]]
        assert await rows(
            "MATCH (a)-[f:FACT {chapter:5}]->(b) RETURN a.name,f.kind,f.paragraph,f.source,b.name"
        ) == [["Ada", "condition", 2, "c" * 64, "Ada"]]
        selected = await graph.recall(6, [], [0.0, 1.0], 3)
        assert [(item.number, item.scene) for item in selected] == [(5, 2), (2, 2), (4, 2)]
        assert selected[0].similarity == 1.0
        # The previous ending, a named chapter and a more similar unnamed chapter.
        assert await recall(6, ["Pier"], [0.0, 1.0], 3) == [5, 1, 2]
        sixth = publication(project, 6, fifth.digest)
        await graph.publish(sixth)
        # The first-person actor in chapter five appears only in a cited change.
        assert await recall(7, ["Ada"], [], 2) == [6, 5]
