"""Writer commands. Inspection and export require neither settings nor a live service."""

import argparse
import asyncio
import sqlite3
import sys
from uuid import uuid4

import httpx
from neo4j import AsyncDriver, AsyncGraphDatabase
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError

from .author import outline
from .branch import create_branch
from .config.settings import Settings
from .content import ContentManager, decode
from .graph import Neo4jGraph, require_empty_graph
from .inspection import inspect_book, report
from .library import approve, database_path, open_library
from .memory import find_phrase, recall
from .model import Model
from .story import Book, Finding, Project, Proposal


def progress(message: str) -> None:
    print(message, flush=True)


async def bootstrap(files: ContentManager, options: argparse.Namespace, model: Model) -> None:
    if files.root.exists():
        raise FileExistsError("Choose a new project directory")
    premise = sys.stdin.read(16001) if options.premise == "-" else options.premise
    if not premise.strip() or len(premise) > 16000:
        raise ValueError("Give a nonblank premise of at most 16000 characters")
    if not (
        1 <= options.chapters <= 120 and 1 <= options.scenes <= 12 and 0 <= options.revisions <= 5
    ):
        raise ValueError("Choose 1–120 chapters, 1–12 scenes per chapter and 0–5 revisions")
    total = options.chapters * options.scenes
    words = options.words if options.words is not None else 650 * total
    if not total <= words <= 1_000_000:
        raise ValueError("Allow at least one word per scene and at most one million words")
    progress("Planning the book")
    candidate = Proposal(
        premise=premise,
        outline=await outline(model, premise, options.chapters, options.scenes, words),
        scenes_per_chapter=options.scenes,
        target_words=words,
        revision_limit=options.revisions,
        quality="strict" if options.strict else "author",
    )
    files.create()
    path = files.write("book.json", candidate.model_dump_json(indent=2).encode())
    progress(f"Proposed plan saved to {path}. Correct any validation errors there before approval.")
    Book.model_validate(candidate.model_dump())


async def generate(
    files: ContentManager, options: argparse.Namespace, model: Model, driver: AsyncDriver
) -> None:
    from .draft import Action, Replacement, Revision
    from .workflow import Writer

    settings = model.settings
    quick = options.command == "quick"
    generating = options.command == "generate"
    limit = options.limit if generating else None
    command: Action = "generate" if quick else options.command
    if generating and options.preview:
        command = "preview"
    note: Finding | Replacement | None = None
    if command == "revise" and options.replace:
        old, new = options.replace
        note = Replacement(scene=options.scene, old=old, new=new)
    elif command == "revise":
        redraft = options.redraft is not None
        instructions = options.redraft if redraft else options.instructions
        if instructions == "-":
            instructions = sys.stdin.read(2001)
        note = Revision(scene=options.scene, repair=instructions, redraft=redraft)
    if limit is not None and limit < 1:
        raise ValueError("Chapter limit must be positive")
    if quick:
        await require_empty_graph(driver, settings.neo4j_database)
        await bootstrap(files, options, model)
    with files.lock():
        if quick or (generating and options.from_candidate):
            if database_path(files).exists():
                raise FileExistsError("Already approved. Resume without --from-candidate.")
            book = decode(Book, files.read("book.json"))
            if not quick:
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
            graph = Neo4jGraph(driver, settings.neo4j_database, library.project)
            writer = Writer(library, model, graph, progress)
            await writer.generate(
                limit or len(library.project.book.outline.chapters), command=command, note=note
            )
            report(library)
            if quick:
                progress(f"Manuscript saved to {library.export()}")


async def run(options: argparse.Namespace) -> None:
    files = ContentManager(options.project_dir)
    if options.command == "branch":
        with files.lock(), open_library(files) as parent:
            create_branch(parent, ContentManager(options.to), options.after)
        progress(
            "Copied the opening. Edit future chapters in the new book.json and approve with a new empty database."
        )
        return
    if options.command == "recall":
        with files.lock(), open_library(files) as library:
            hits = find_phrase(files, library.accepted, options.query)
            if not hits and library.accepted and library.project.dimensions:
                settings = Settings()
                if library.project.services != settings.binding:
                    raise ValueError("Restore this project's approved models and database settings")
                async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
                    hits = await recall(
                        files, library.accepted, options.query, Model(settings, client)
                    )
            if not hits:
                progress("No matching passages in accepted chapters.")
            for hit in hits:
                progress(
                    f"Chapter {hit.number}, scene {hit.scene}, paragraph {hit.paragraph}\n{hit.text}"
                )
        return
    if options.command in {"status", "export"}:
        inspect_book(files, options)
        return

    settings = Settings()
    async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
        model = Model(settings, client)
        if options.command == "bootstrap":
            await bootstrap(files, options, model)
            progress(
                "Review book.json, then run generate with --from-candidate and the same -p path."
            )
            return
        if not settings.neo4j_uri or not settings.neo4j_password:
            raise ValueError("Set SAGA_NEO4J_URI and SAGA_NEO4J_PASSWORD in saga.env")
        auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
        async with AsyncGraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
            await generate(files, options, model, driver)


def execute(options: argparse.Namespace) -> None:
    try:
        asyncio.run(run(options))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print(
            "Cancelled. Resume approved books with generate and the same -p path.", file=sys.stderr
        )
        sys.exit(130)
    except ValidationError as error:
        sys.exit(f"Invalid {error.title}. {error}")
    except (DriverError, Neo4jError) as error:
        sys.exit(
            f"Neo4j failed ({type(error).__name__}). Check the selected database and credentials."
        )
    except httpx.HTTPStatusError as error:
        sys.exit(
            f"Model service returned HTTP {error.response.status_code}. Check its request settings."
        )
    except httpx.HTTPError as error:
        sys.exit(f"Model service failed ({type(error).__name__}). Check the configured endpoints.")
    except TimeoutError:
        sys.exit("Model request timed out. Check the server and SAGA_TIMEOUT_SECONDS.")
    except BlockingIOError:
        sys.exit("Project is busy. Wait for the other SAGA command to finish.")
    except (ValueError, OSError, sqlite3.Error) as error:
        sys.exit(f"SAGA stopped. {error}")
