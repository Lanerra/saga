"""Rebuild a verified copy of accepted story memory without touching the original graph."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from neo4j import AsyncDriver

from .author import Author
from .branch import Opening
from .config.settings import Services
from .content import ContentManager, decode
from .graph import Neo4jGraph, require_empty_graph
from .library import Library, approve, chapter_path, database_path, open_library
from .model import Model
from .story import Account, Book, Digest, Project, Publication, Record, ScenePlan


@dataclass(frozen=True)
class RepairReport:
    chapters: int
    scenes: int
    missing: int
    affected: tuple[int, ...]
    blocked: str
    source: str
    needs_facts: int | None = None


def _blocked(library: Library) -> str:
    if library.pending:
        return "Finish publishing the pending chapter before repairing memory."
    if library.preview:
        return "Finish reviewing and accepting the held draft before repairing memory."
    if library.database.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
    ).fetchone():
        thread = f"{library.project.identity}/{len(library.accepted) + 1}"
        if library.database.execute(
            "SELECT 1 FROM checkpoints WHERE thread_id=? LIMIT 1", (thread,)
        ).fetchone():
            return "Resume the interrupted chapter and finish it before repairing memory."
    if not library.accepted:
        return "Accept a chapter before repairing story memory."
    if any("coverage" not in item.review.model_fields_set for item in library.accepted):
        return "This manuscript predates SAGA 2.0 review evidence and cannot be repaired."
    if len(library.accepted) < len(library.opening):
        return "Finish copying the branch opening before repairing memory."
    return ""


def assess(library: Library) -> RepairReport:
    outline = library.project.book.outline
    affected: list[int] = []
    missing = 0
    needs_facts = None
    for chapter in library.accepted:
        if chapter.mention_rule == "script":
            continue
        current = [outline.mentions(library.files.text(item)) for item in chapter.scenes]
        if current == chapter.mentions:
            continue
        affected.append(chapter.number)
        missing += sum(
            len(set(names).difference(previous))
            for names, previous in zip(current, chapter.mentions, strict=True)
        )
        for fact in chapter.review.facts:
            names = set(current[fact.scene - 1])
            if chapter.viewpoints:
                names.add(chapter.viewpoints[fact.scene - 1])
            if not {fact.subject, fact.target} <= names:
                needs_facts = needs_facts or chapter.number
                break
    return RepairReport(
        len(library.accepted),
        sum(len(chapter.scenes) for chapter in library.accepted),
        missing,
        tuple(affected),
        _blocked(library),
        library.previous or library.project.digest,
        needs_facts,
    )


def check(files: ContentManager) -> RepairReport:
    with files.lock(), open_library(files) as library:
        return assess(library)


def staging(destination: Path) -> Path:
    return destination.with_name(f".{destination.name}.repair")


class RepairJob(Record):
    identity: str
    source: Digest
    services: Digest
    full: bool
    force: bool


class SavedAccount(Record):
    chapter: Digest
    account: Account
    account_digest: Digest


def _settings(project: Project, original: Services, destination: Services) -> Services:
    approved = original.for_book(project.services)
    if not approved:
        raise ValueError("Restore the original book’s approved model and graph settings.")
    if not destination.neo4j_uri or (
        destination.neo4j_uri == approved.neo4j_uri
        and destination.neo4j_database.casefold() == approved.neo4j_database.casefold()
    ):
        raise ValueError("Choose a separate empty Neo4j database for the repaired book.")
    expected = approved.model_copy(
        update={
            "neo4j_uri": destination.neo4j_uri,
            "neo4j_database": destination.neo4j_database,
        }
    )
    settings = destination.for_book(expected.binding)
    if not settings or settings.model != project.model or settings.dimensions != project.dimensions:
        raise ValueError("Use the original book’s writer and embedding settings for repair.")
    return settings


async def _rebuild(
    source: Library,
    files: ContentManager,
    model: Model,
    chapter: Publication,
    full: bool,
) -> Publication:
    book = source.project.book
    plan = source.files.get(ScenePlan, chapter.plan)
    scenes = [source.files.text(item) for item in chapter.scenes]
    mentions = [book.outline.mentions(text) for text in scenes]
    review = chapter.review
    if full:
        author = Author(model, book, chapter.number, [], "", {})
        name = f"repair/{chapter.number:03d}.json"
        if files.path(name).exists():
            saved = decode(SavedAccount, files.read(name))
            if saved.chapter != chapter.digest or saved.account.digest != saved.account_digest:
                raise ValueError("Repair checkpoint does not match the original chapter")
            account = saved.account
        else:
            account = await author.account(plan, scenes)
        author.validate_facts(account, len(scenes))
        account.check(book, mentions, chapter.viewpoints)
        # Scene vectors describe the accepted events. Only the facts are re-extracted.
        review = review.model_copy(update={"facts": account.facts})
        review.checked(book, chapter.number, plan, scenes)
        files.write(
            name,
            SavedAccount(
                chapter=chapter.digest, account=account, account_digest=account.digest
            ).encode(),
        )
    return chapter.model_copy(
        update={"mention_rule": "script", "mentions": mentions, "review": review}
    )


def _book(source: Library, files: ContentManager, chapters: list[Publication]) -> Book:
    book = source.project.book
    if not book.branch:
        return book
    opening = decode(Opening, source.files.read("branch.json"))
    updated = opening.model_copy(
        update={
            "chapters": [
                entry.model_copy(update={"mention_rule": item.mention_rule, "review": item.review})
                for entry, item in zip(
                    opening.chapters, chapters[: len(opening.chapters)], strict=True
                )
            ]
        }
    )
    files.write("branch.json", updated.encode())
    return book.model_copy(update={"branch": updated.digest})


async def _publish(
    source: Library,
    target: Library,
    chapters: list[Publication],
    graph: Neo4jGraph,
    progress: Callable[[str], None],
) -> None:
    pending = target.pending
    await graph.open([c.digest for c in target.accepted], pending.digest if pending else None)
    previous = None
    for original in chapters:
        chapter = original.model_copy(
            update={"project": target.project.digest, "previous": previous}
        )
        previous = chapter.digest
        number = chapter.number
        if number <= len(target.accepted):
            if target.accepted[number - 1].digest != previous:
                raise ValueError("Repaired history differs from the saved work")
            continue
        progress(f"Restoring chapter {number} of {len(chapters)}")
        if target.pending:
            if target.pending.digest != previous:
                raise ValueError("Pending repair differs from the saved work")
        else:
            for digest in [chapter.plan, *chapter.scenes]:
                target.files.put(source.files.text(digest))
            target.stage(chapter)
        target.check_destination(number)
        await graph.publish(chapter)
        target.accept(chapter)
    if len(target.accepted) != len(chapters) or target.pending or target.preview:
        raise ValueError("Unexpected chapters in the repaired book")


async def _start(
    files: ContentManager,
    driver: AsyncDriver,
    settings: Services,
    source: str,
    full: bool,
    force: bool,
) -> RepairJob:
    request = RepairJob(
        identity=str(uuid4()), source=source, services=settings.binding, full=full, force=force
    )
    if files.root.exists():
        if not files.path("repair.json").exists():
            raise FileExistsError("The temporary repair directory is already in use.")
        job = decode(RepairJob, files.read("repair.json"))
        if job != request.model_copy(update={"identity": job.identity}):
            raise ValueError(
                "An unfinished repair needs the same book, settings and choices. "
                "Choose a new destination to start over."
            )
        if not database_path(files).exists():
            await require_empty_graph(driver, settings.neo4j_database)
        return job
    await require_empty_graph(driver, settings.neo4j_database)
    files.root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=files.root.parent, prefix=".saga-") as temporary:
        initial = ContentManager(Path(temporary))
        initial.write("repair.json", request.encode())
        initial.publish_directory(files.root)
    return request


async def repair(
    source: ContentManager,
    destination: ContentManager,
    original: Services,
    model: Model,
    driver: AsyncDriver,
    progress: Callable[[str], None],
    *,
    full: bool,
    force: bool = False,
    expected: str | None = None,
) -> None:
    if destination.root.is_relative_to(source.root) or any(
        parent.exists() and parent.samefile(source.root) for parent in destination.root.parents
    ):
        raise ValueError("Put the repaired copy outside the original book.")
    if destination.root.name.startswith(".") and destination.root.name.endswith(".repair"):
        raise ValueError("Choose a destination outside the reserved .NAME.repair folders.")
    if destination.root.exists():
        raise FileExistsError("Choose a new destination for the repaired copy.")
    files = ContentManager(staging(destination.root))
    if files.root == source.root:
        raise ValueError("Choose a destination separate from the original book.")
    with source.lock(), open_library(source) as library:
        report = assess(library)
        if expected is not None and expected != report.source:
            raise ValueError("The book changed. Check its memory again.")
        if report.blocked:
            raise ValueError(report.blocked)
        if not report.affected and not force:
            raise ValueError("No memory changes detected. Use Force to repair every chapter.")
        if report.needs_facts and not full:
            raise ValueError(
                f"Chapter {report.needs_facts} has a fact that needs new evidence. Use full repair."
            )
        settings = _settings(library.project, original, model.settings)
        job = await _start(files, driver, settings, report.source, full, force)
        with files.lock(repairing=True):
            if files.read("repair.json") != job.encode():
                raise ValueError("The repair checkpoint changed.")
            chapters = []
            for chapter in library.accepted:
                if force or chapter.number in report.affected:
                    progress(f"Repairing memory for chapter {chapter.number} of {report.chapters}")
                    chapter = await _rebuild(library, files, model, chapter, full)
                chapters.append(chapter)
            book = _book(library, files, chapters)
            project = library.project.model_copy(
                update={"identity": job.identity, "book": book, "services": settings.binding}
            )
            files.write("book.json", book.encode())
            if not database_path(files).exists():
                approve(files, project)
            graph = Neo4jGraph(driver, settings.neo4j_database, project)
            with open_library(files, writable=True) as target:
                if target.project.digest != project.digest:
                    raise ValueError("The repair has a different approval record.")
                await _publish(library, target, chapters, graph, progress)
            progress("Verifying the repaired manuscript and graph")
            with open_library(files) as verified:
                for chapter in verified.accepted:
                    path = chapter_path(chapter.number)
                    if files.read(path) != source.read(path):
                        raise ValueError("Repaired manuscript differs from the original.")
                await graph.verify_copy(verified.accepted)
            files.publish_directory(destination.root)
