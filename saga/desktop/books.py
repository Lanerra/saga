"""Desktop views of the same sealed chapters and workflow used by the CLI."""

import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import httpx
from PySide6.QtCore import QFile

from ..branch import Opening, create_branch
from ..content import ContentManager, decode
from ..draft import Action, Draft, Replacement
from ..library import database_path, open_library
from ..model import Model
from ..repair import RepairJob, RepairReport, assess
from ..service import graph_driver, write
from ..story import Assessment, Finding, Project, Proposal, Publication, Reference, ScenePlan
from .managed import ManagedGraph
from .profiles import Profile, Shelf


@dataclass(frozen=True)
class ChapterText:
    number: int
    scenes: list[str]
    review: Assessment
    references: list[Reference]
    originals: list[str]


@dataclass(frozen=True)
class Story:
    files: ContentManager
    plan: Proposal
    opening: int = 0
    project: Project | None = None
    history: tuple[Publication, ...] = ()
    words: int = 0
    held: ChapterText | None = None
    preview: str | None = None
    pending: bool = False
    repair: RepairReport | None = None

    @property
    def chapters(self) -> list[ChapterText]:
        return [
            ChapterText(
                c.number, [self.files.text(item) for item in c.scenes], c.review, c.references, []
            )
            for c in self.history
        ]

    @property
    def complete(self) -> bool:
        return len(self.history) == len(self.plan.outline.chapters)

    @property
    def expected(self) -> str:
        if self.preview:
            return self.preview
        if self.history:
            return self.history[-1].digest
        return self.project.digest if self.project else self.plan.digest

    def export(self, destination: Path | None = None) -> Path:
        with self.files.lock(), open_library(self.files) as library:
            path = library.export()
            if not destination or destination == path:
                return path
            if destination.suffix.casefold() != ".md":
                raise ValueError("Save your manuscript as a Markdown (.md) file.")
            return ContentManager(destination.parent).write(destination.name, path.read_bytes())

    def branch(self, path: Path, after: int) -> None:
        with self.files.lock(), open_library(self.files) as library:
            create_branch(library, ContentManager(path), after)


def snapshot(path: Path) -> Story:
    files = ContentManager(path)
    with files.lock():
        if not database_path(files).exists():
            plan = decode(Proposal, files.read("book.json"))
            opening = 0
            if plan.branch:
                branch = decode(Opening, files.read("branch.json"))
                if branch.digest != plan.branch:
                    raise ValueError("Branch opening checksum mismatch")
                opening = len(branch.chapters)
            return Story(files, plan, opening)
        with open_library(files) as library:
            held = None
            if library.preview:
                draft = files.get(Draft, library.preview)
                if not draft.plan or not draft.review:
                    raise ValueError("Incomplete draft")
                scenes = [files.text(item) for item in draft.scenes]
                review = draft.checked_review(library, files.get(ScenePlan, draft.plan), scenes)
                held = ChapterText(
                    draft.number,
                    scenes,
                    review,
                    draft.sources(library).references,
                    [files.text(item) for item in draft.originals],
                )
            return Story(
                files,
                library.project.book,
                len(library.opening),
                library.project,
                tuple(library.accepted),
                library.words,
                held,
                library.preview,
                library.pending is not None,
                assess(library),
            )


async def work_on(
    story: Story,
    shelf: Shelf,
    server: ManagedGraph,
    progress: Callable[[str], None],
    action: Action,
    note: Finding | Replacement | None = None,
) -> None:
    path = story.files.root
    if story.project:
        profile = shelf.bound(path, story.project.services)
    else:
        defaults = shelf.defaults()
        if not defaults:
            raise ValueError("Connect a writing model in Settings first.")
        with story.files.lock():
            profile = shelf.bind(path, defaults)
    if profile.managed and profile.managed != server.active:
        progress("Opening this book’s private graph…")
    server.open(profile, create=not story.project)
    async with (
        httpx.AsyncClient(trust_env=False, timeout=None) as client,
        graph_driver(profile.services) as driver,
    ):
        await write(
            story.files,
            Model(profile.services, client),
            driver,
            action,
            progress,
            from_candidate=story.project is None,
            expected=story.expected,
            note=note,
        )


def move_to_trash(path: Path) -> Path:
    file = QFile(str(path))
    if not file.moveToTrash():
        raise OSError(f"Could not move {path} to the Trash.")
    return Path(file.fileName())


def unfinished_repairs(files: ContentManager, shelf: Shelf) -> list[Path]:
    """Interrupted repair copies of this book, found by the chapter they started after."""
    if not database_path(files).exists():
        return []
    with open_library(files) as library:
        starts = {library.project.digest, *(chapter.digest for chapter in library.accepted)}
    found = []
    for record in sorted(shelf.books.glob(".*.repair/repair.json")):
        try:
            job = decode(RepairJob, record.read_bytes())
        except (OSError, ValueError):
            continue
        if job.source in starts:
            found.append(record.parent)
    return found


def delete_book(path: Path, shelf: Shelf, server: ManagedGraph) -> None:
    """Move a book, its private graph and its connection settings to the Trash together.

    An unfinished repair of the book can no longer be resumed, so it goes too.
    """
    files = ContentManager(path)
    with ExitStack() as locks:
        locks.enter_context(files.lock())
        folders = [(path, path)]
        for copy in unfinished_repairs(files, shelf):
            locks.enter_context(ContentManager(copy).lock(repairing=True))
            folders.append((copy, copy.with_name(copy.name[1:].removesuffix(".repair"))))
        items: list[Path] = []
        for folder, destination in folders:
            connection = shelf.profile_path(destination)
            graph = None
            if connection.exists():
                try:
                    profile = Profile.load(connection)
                except ValueError as error:
                    raise ValueError(
                        f"Could not read this book’s connection settings, so its graph is unknown. Check {connection}"
                    ) from error
                graph = server.release(profile)
            items.extend(item for item in (folder, graph, connection) if item)
        moved: list[tuple[Path, Path]] = []
        try:
            for item in items:
                if item.exists():
                    moved.append((item, move_to_trash(item)))
        except OSError:
            for original, trashed in reversed(moved):
                os.rename(trashed, original)
            raise
