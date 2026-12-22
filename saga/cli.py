"""Writer commands. Inspection and export require neither settings nor a live service."""

import argparse
import asyncio
import sqlite3
import sys
from pathlib import Path

import httpx
from neo4j import AsyncDriver
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError
from pydantic_settings import DotEnvSettingsSource

from .assistant import Exchange, ask, citation, revised
from .branch import Opening, create_branch
from .config.settings import Services, Settings
from .content import ContentManager, decode
from .editing import inspire, rename
from .graph import require_empty_graph
from .history import editable, save_plan, step
from .inspection import inspect_book, report
from .library import database_path, open_library
from .model import Model
from .service import BookRequest, graph_driver, propose, search, write
from .story import Book, Finding


def progress(message: str) -> None:
    print(message, flush=True)


async def bootstrap(files: ContentManager, options: argparse.Namespace, model: Model) -> None:
    target = options.characters if options.characters is not None else options.words
    request = BookRequest(
        premise=sys.stdin.read(16001) if options.premise == "-" else options.premise,
        chapters=options.chapters,
        scenes=options.scenes,
        words=target if target is not None else 650 * options.chapters * options.scenes,
        length_unit="characters" if options.characters is not None else "words",
        revisions=options.revisions,
        strict=options.strict,
    )
    progress("Planning the book")
    candidate = await propose(files, request, model)
    progress(
        f"Proposed plan saved to {files.root / 'book.json'}. Correct any validation errors there before approval."
    )
    Book.model_validate(candidate.model_dump())


async def generate(
    files: ContentManager, options: argparse.Namespace, model: Model, driver: AsyncDriver
) -> None:
    from .draft import Action, Replacement, Revision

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
    if quick:
        await require_empty_graph(driver, settings.neo4j_database)
        await bootstrap(files, options, model)
    await write(
        files,
        model,
        driver,
        command,
        progress,
        from_candidate=quick or (generating and options.from_candidate),
        limit=limit,
        note=note,
    )
    with files.lock(), open_library(files) as library:
        report(library)
        if quick:
            progress(f"Manuscript saved to {library.export()}")


async def chat(options: argparse.Namespace, model: Model) -> None:
    files = ContentManager(options.project_dir) if options.project_dir else None
    approved = files if files and database_path(files).exists() else None
    proposal = editable(files) if files and not approved else None
    form = proposal.model_dump() if proposal else {"premise": options.premise or "", "style": ""}
    opening = (
        len(decode(Opening, files.read("branch.json")).chapters)
        if files and proposal and proposal.branch
        else 0
    )
    conversation: list[Exchange] = []
    while True:
        if options.question is None:
            progress("Your question (blank to finish)")
            question = sys.stdin.readline().strip()
            if not question:
                return
        else:
            question = options.question
        reply = await ask(model, question, conversation, form, opening=opening, files=approved)
        conversation.append(reply.exchange)
        progress(reply.exchange.answer)
        for source in reply.sources:
            progress(f"{citation(source)}\n{source.text}")
        if approved and not reply.sources:
            progress("No matching passages. Try an exact phrase or character name.")
        for i, change in enumerate(reply.changes, 1):
            progress(f"{i}. {change.label}\n- {change.before}\n+ {change.after}")
        if options.question is not None:
            return
        if reply.changes:
            progress("Apply which numbers? Separate with spaces, or press Enter to skip.")
            indices = set(map(int, sys.stdin.readline().split()))
            if not indices:
                continue
            if not indices.issubset(range(1, len(reply.changes) + 1)):
                raise ValueError("Select only displayed changes.")
            form = revised(form, [reply.changes[i - 1] for i in sorted(indices)])
            if files and proposal:
                proposal = save_plan(files, proposal, Book.model_validate(form))
                progress("Saved book.json. Use saga undo to reverse this edit.")
            else:
                progress(f"Premise — {form['premise']}\nStyle — {form['style']}")


def repair_settings(
    original: Services, database: str | None, destination_env: Path | None
) -> Services:
    if destination_env is None:
        if not database or not database.strip():
            raise ValueError(
                "Choose a separate empty database with --database or --destination-env."
            )
        return original.model_copy(update={"neo4j_database": database})
    if not destination_env.is_file():
        raise FileNotFoundError(f"Missing destination settings at {destination_env}")
    graph = DotEnvSettingsSource(Settings, env_file=destination_env)()
    keys = {"neo4j_uri", "neo4j_database", "neo4j_user", "neo4j_password"}
    if graph.keys() - keys or not graph.get("neo4j_uri") or not graph.get("neo4j_password"):
        raise ValueError(
            "Use only SAGA_NEO4J_* settings in --destination-env. Include the URI and password."
        )
    return Services.model_validate(original.model_dump(exclude=keys) | graph)


async def repair_book(files: ContentManager, options: argparse.Namespace) -> None:
    from .repair import check, repair

    scan = check(files)
    progress(f"Accepted chapters: {scan.chapters} · Scenes: {scan.scenes}")
    progress(f"Missing name links: {scan.missing}")
    progress("Affected chapters: " + (", ".join(map(str, scan.affected)) or "none"))
    if scan.needs_facts:
        progress(f"A fact in chapter {scan.needs_facts} needs new evidence. Choose --full.")
    if options.check:
        if scan.blocked:
            progress(scan.blocked)
        return
    if scan.blocked:
        raise ValueError(scan.blocked)
    if not scan.affected and not options.force:
        progress("No repair needed. Use --force to process every accepted chapter.")
        return
    destination = ContentManager(options.to or files.root.with_name(files.root.name + "-repaired"))
    original = Settings()
    settings = repair_settings(original, options.database, options.destination_env)
    progress(f"Repairing a separate copy at {destination.root}. Repeat this command to resume.")
    async with (
        httpx.AsyncClient(trust_env=False, timeout=None) as client,
        graph_driver(settings) as driver,
    ):
        await repair(
            files,
            destination,
            original,
            Model(settings, client),
            driver,
            progress,
            full=options.full,
            force=options.force,
            expected=scan.source,
        )
    progress(
        f"Repaired book saved to {destination.root}. Keep its database settings with the copy."
    )


async def run(options: argparse.Namespace) -> None:
    if options.command == "vision":
        from .vision import describe, detect

        async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
            model = Model(Settings(), client)
            if options.image:
                progress(await describe(model, options.image, confirmed=options.confirm_vision))
            else:
                supported = await detect(model)
                progress(
                    "Vision — "
                    + {True: "supported", False: "unavailable", None: "unknown"}[supported]
                )
        return
    if options.command == "chat":
        async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
            await chat(options, Model(Settings(), client))
        return
    if options.command == "inspire":
        progress(inspire(options.category, []))
        return
    files = ContentManager(options.project_dir)
    if options.command == "repair":
        await repair_book(files, options)
        return
    if options.command in {"undo", "redo"}:
        step(files, redo=options.command == "redo")
        progress("Restored book.json.")
        return
    if options.command == "rename":
        original = editable(files)
        form = original.model_dump()
        for change in rename(form, options.old, options.new):
            progress(f"{change.label}\n- {change.before}\n+ {change.after}")
            change.apply(form)
        revised = Book.model_validate(form)
        if options.apply:
            save_plan(files, original, revised)
            progress("Saved book.json.")
        else:
            progress("Preview only. Repeat with --apply to save.")
        return
    if options.command == "branch":
        with files.lock(), open_library(files) as parent:
            create_branch(parent, ContentManager(options.to), options.after)
        progress(
            "Copied the opening. Edit future chapters in the new book.json and approve with a new empty database."
        )
        return
    if options.command == "recall":
        hits = await search(files, options.query, Settings)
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
        async with graph_driver(settings) as driver:
            await generate(files, options, model, driver)


def execute(options: argparse.Namespace) -> None:
    try:
        asyncio.run(run(options))
    except (KeyboardInterrupt, asyncio.CancelledError):
        if options.command == "repair":
            print("Cancelled. Repeat the same repair command to resume.", file=sys.stderr)
        else:
            print(
                "Cancelled. Resume approved books with generate and the same -p path.",
                file=sys.stderr,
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
