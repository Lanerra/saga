import os
from pathlib import Path
from uuid import uuid4

import pytest

from saga.content import ContentManager
from saga.library import approve
from saga.story import Book, Chapter, Entity, Outline, Project


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live-installer",
        action="store_true",
        help="Download dependencies and install, update and uninstall in temporary storage",
    )
    parser.addoption(
        "--managed-runtime",
        type=Path,
        help="Exercise private Neo4j stores under pytest temp with this installed runtime directory",
    )
    parser.addoption(
        "--disposable-neo4j",
        type=Path,
        help="Absolute path to a test saga.env for an EMPTY disposable loopback database",
    )


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for key in os.environ:
        if key.startswith(("SAGA_", "LANGCHAIN_", "LANGSMITH_")):
            monkeypatch.delenv(key)


@pytest.fixture
def book() -> Book:
    outline = Outline(
        title="The Fare",
        style="First person, present tense.",
        setting="A floodbound port with one boat.",
        entities=[
            Entity(name="Ada", kind="character", description="Ferryman"),
            Entity(name="Ben", kind="character", description="Passenger"),
            Entity(name="Pier", kind="place", description="Old dock"),
        ],
        viewpoints=["Ada", "Ben"],
        chapters=[
            Chapter(title="Arrival", beat="Ada meets Ben at the Pier."),
            Chapter(title="Departure", beat="Ada brings Ben to safety."),
        ],
    )
    return Book(
        premise="Ada must get Ben across before dawn.",
        outline=outline,
        target_words=403,
        scenes_per_chapter=2,
        revision_limit=1,
        quality="author",
    )


@pytest.fixture
def planned_book(book: Book) -> Book:
    data = book.model_dump()
    data["outline"]["chapters"] = [
        {
            "title": "Arrival",
            "scenes": [
                {
                    "viewpoint": "Ada",
                    "place": "Pier",
                    "start": "The tide is rising.",
                    "action": "Ben offers Ada a coin.",
                    "turn": "Ada points to the boat.",
                },
                {
                    "viewpoint": "Ada",
                    "place": "Pier",
                    "start": "Ben still holds the coin.",
                    "action": "Ada refuses the fare.",
                    "turn": "The sail fills.",
                },
            ],
        },
        {
            "title": "Departure",
            "scenes": [
                {
                    "viewpoint": "Ada",
                    "place": "Pier",
                    "start": "The rope is taut.",
                    "action": "Ada releases the rope.",
                    "turn": "Ben raises the lantern.",
                },
                {
                    "viewpoint": "Ada",
                    "place": "Pier",
                    "start": "It is almost dawn.",
                    "action": "Ada steers.",
                    "turn": "Ben steps ashore.",
                },
            ],
        },
    ]
    return Book.model_validate(data)


@pytest.fixture
def project(book: Book) -> Project:
    return Project(
        version=2, identity=str(uuid4()), book=book, model="writer", services="a" * 64, dimensions=0
    )


@pytest.fixture
def files(tmp_path: Path, project: Project) -> ContentManager:
    return create_book(tmp_path, project)


def create_book(directory: Path, project: Project) -> ContentManager:
    content = ContentManager(directory / "book")
    content.create()
    content.write("book.json", project.book.model_dump_json(indent=2).encode())
    with content.lock():
        approve(content, project)
    return content


@pytest.fixture
def strict_files(tmp_path: Path, project: Project) -> ContentManager:
    strict = project.book.model_copy(update={"quality": "strict", "revision_limit": 0})
    return create_book(tmp_path, project.model_copy(update={"book": strict}))


@pytest.fixture
def semantic_files(tmp_path: Path, project: Project) -> ContentManager:
    return create_book(tmp_path, project.model_copy(update={"dimensions": 2}))


@pytest.fixture
def long_book(tmp_path: Path, project: Project) -> ContentManager:
    data = project.book.model_dump()
    data["target_words"] = 120_000
    data["outline"]["chapters"] = [
        {"title": f"Crossing {number}", "beat": f"Ada takes Ben across on day {number}."}
        for number in range(1, 121)
    ]
    return create_book(tmp_path, project.model_copy(update={"book": Book.model_validate(data)}))
