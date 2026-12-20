"""Authoring operations shared by the command line and desktop."""

from collections.abc import Callable
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx
from neo4j import AsyncDriver, AsyncGraphDatabase
from pydantic import Field, model_validator

from .author import outline
from .branch import read_opening
from .config.settings import Services
from .content import ContentManager, decode, replace_private
from .graph import Neo4jGraph, require_empty_graph
from .library import approve, database_path, open_library
from .memory import Passage, find_phrase, recall
from .model import Model
from .story import Book, Finding, Project, Proposal, Record

if TYPE_CHECKING:
    from .draft import Action, Replacement


class BookRequest(Record):
    premise: str = Field(min_length=1, max_length=16000, pattern=r"\S")
    chapters: int = Field(ge=1, le=120)
    scenes: int = Field(ge=1, le=12)
    words: int = Field(ge=1, le=1_000_000)
    revisions: int = Field(default=1, ge=0, le=5)
    strict: bool = False

    @model_validator(mode="after")
    def check_length(self) -> "BookRequest":
        if self.words < self.chapters * self.scenes:
            raise ValueError("Allow at least one word per scene")
        return self


async def propose(files: ContentManager, request: BookRequest, model: Model) -> Proposal:
    if files.root.exists():
        raise FileExistsError("Choose a new project directory")
    candidate = Proposal(
        premise=request.premise,
        outline=await outline(
            model, request.premise, request.chapters, request.scenes, request.words
        ),
        scenes_per_chapter=request.scenes,
        target_words=request.words,
        revision_limit=request.revisions,
        quality="strict" if request.strict else "author",
    )
    files.create()
    files.write("book.json", candidate.model_dump_json(indent=2).encode())
    return candidate


def save_plan(files: ContentManager, original: Proposal, edited: Proposal) -> Book:
    with files.lock():
        if database_path(files).exists():
            raise ValueError("An approved plan cannot be changed. Start a branch instead.")
        if decode(Proposal, files.read("book.json")) != original:
            raise ValueError("The plan changed. Reopen the book before editing.")
        book = Book.model_validate(edited.model_dump())
        read_opening(files, book)
        replace_private(files.path("book.json"), book.model_dump_json(indent=2).encode())
        return book


def graph_driver(settings: Services) -> AsyncDriver:
    if not settings.neo4j_uri or not settings.neo4j_password:
        raise ValueError("Set SAGA_NEO4J_URI and SAGA_NEO4J_PASSWORD in saga.env")
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    return AsyncGraphDatabase.driver(settings.neo4j_uri, auth=auth)


async def write(
    files: ContentManager,
    model: Model,
    driver: AsyncDriver,
    action: "Action",
    progress: Callable[[str], None],
    *,
    from_candidate: bool = False,
    expected: str | None = None,
    limit: int | None = None,
    note: "Finding | Replacement | None" = None,
) -> None:
    from .workflow import Writer

    if limit is not None and limit < 1:
        raise ValueError("Chapter limit must be positive")
    settings = model.settings
    with files.lock():
        if from_candidate:
            if database_path(files).exists():
                raise FileExistsError("Already approved. Resume without --from-candidate.")
            book = decode(Book, files.read("book.json"))
            if expected and book.digest != expected:
                raise ValueError("The plan changed. Reopen the book before approval.")
            read_opening(files, book)
            await require_empty_graph(driver, settings.neo4j_database)
            project = Project(
                version=2,
                identity=str(uuid4()),
                book=book,
                model=settings.model,
                services=settings.binding,
                dimensions=settings.dimensions,
            )
            approve(files, project)
        with open_library(files, writable=True) as library:
            if library.project.services != settings.binding:
                raise ValueError("Restore this project's approved models and database settings")
            if (
                not from_candidate
                and expected
                and expected != (library.preview or library.previous or library.project.digest)
            ):
                raise ValueError("This draft changed. Reopen the book to continue.")
            graph = Neo4jGraph(driver, settings.neo4j_database, library.project)
            writer = Writer(library, model, graph, progress)
            await writer.generate(
                limit or len(library.project.book.outline.chapters), command=action, note=note
            )


async def search(
    files: ContentManager, query: str, settings: Callable[[], Services]
) -> list[Passage]:
    with files.lock(), open_library(files) as library:
        hits = find_phrase(files, library.accepted, query)
        if hits or not library.accepted or not library.project.dimensions:
            return hits
        configured = settings()
        if library.project.services != configured.binding:
            raise ValueError("Restore this project's approved models and database settings")
        async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
            return await recall(files, library.accepted, query, Model(configured, client))
