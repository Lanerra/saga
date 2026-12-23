"""Desktop views of the same sealed chapters and workflow used by the CLI."""

import sqlite3
import stat
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import httpx
from PySide6.QtCore import QFile

from ..branch import Opening, create_branch
from ..content import ContentManager, decode, move_exclusive
from ..draft import Action, Draft, Replacement
from ..library import database_path, open_library
from ..model import Model
from ..repair import RepairJob, RepairReport, assess
from ..service import graph_driver, write
from ..story import (
    Assessment,
    Finding,
    Project,
    Proposal,
    Publication,
    Reference,
    ScenePlan,
    checksum,
)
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


@dataclass(frozen=True)
class Shelved:
    """What the library showed at a path, so a later delete cannot reach a replacement."""

    device: int
    inode: int
    plan: str | None


def has_plan(path: Path) -> bool:
    """A book folder holds a regular book.json, even a damaged one."""
    try:
        return stat.S_ISREG((path / "book.json").lstat().st_mode)
    except OSError:
        return False


def shelved(path: Path) -> Shelved:
    info = path.lstat()
    plan = None
    if has_plan(path):
        try:
            plan = checksum((path / "book.json").read_bytes())
        except OSError:
            pass
    return Shelved(info.st_dev, info.st_ino, plan)


def move_to_trash(path: Path) -> Path:
    file = QFile(str(path))
    if not file.moveToTrash():
        raise OSError(f"Could not move {path} to the Trash.")
    return Path(file.fileName())


def _starts(path: Path) -> set[str]:
    """Checkpoints an unfinished repair of this book may have started from."""
    files = ContentManager(path)
    if not database_path(files).exists():
        return set()
    with open_library(files) as library:
        return {library.project.digest, *(chapter.digest for chapter in library.accepted)}


def unfinished_repairs(path: Path, shelf: Shelf) -> list[Path]:
    """Interrupted repair copies started from this book's checkpoints.

    A repair records the checkpoint it started from, not the folder, so any copy of the
    book, listed or not, could resume it. Deleting one is therefore the author's choice.
    """
    try:
        starts = _starts(path)
    except (OSError, ValueError, sqlite3.Error):
        return []
    found = []
    for record in sorted(shelf.books.glob(".*.repair/repair.json")):
        try:
            job = decode(RepairJob, record.read_bytes())
        except (OSError, ValueError):
            continue
        if job.source in starts:
            found.append(record.parent)
    return found


def delete_book(
    path: Path,
    shelf: Shelf,
    server: ManagedGraph,
    expected: Shelved,
    repairs: tuple[Path, ...] = (),
) -> list[str]:
    """Move a book, its private graph and its connection settings to the Trash together.

    Unfinished repairs go too only when the author chose them and they still started from
    this book. The manuscript moves last, and a failure puts back what moved without
    replacing anything created since. Returns notes about anything left in place.
    """
    files = ContentManager(path)
    notes: list[str] = []
    with ExitStack() as locks:
        locks.enter_context(files.lock())
        if expected.plan is None or shelved(path) != expected:
            raise ValueError("This book changed since the library was shown. Select it again.")
        folders = [(path, path)]
        chosen = [copy for copy in unfinished_repairs(path, shelf) if copy in repairs]
        for copy in chosen:
            locks.enter_context(ContentManager(copy).lock(repairing=True))
            folders.append((copy, copy.with_name(copy.name[1:].removesuffix(".repair"))))
        items: list[Path] = []
        for folder, destination in reversed(folders):
            connection = shelf.profile_path(destination)
            if connection.exists():
                try:
                    profile = Profile.load(connection)
                except ValueError:
                    notes.append(
                        "Its connection settings were unreadable, so any private graph was "
                        f"left in {server.root}."
                    )
                else:
                    if graph := server.release(profile):
                        items.append(graph)
                items.append(connection)
            items.append(folder)
        moved: list[tuple[Path, Path]] = []
        try:
            for item in items:
                if item.exists():
                    if item == path and shelved(path) != expected:
                        raise OSError("The book folder was replaced while deleting it.")
                    moved.append((item, move_to_trash(item)))
        except OSError as error:
            stranded = []
            for original, trashed in reversed(moved):
                try:
                    move_exclusive(trashed, original)
                except OSError:
                    stranded.append(f"{trashed} belongs at {original}")
            if stranded:
                raise OSError(
                    f"{error} Some parts could not be put back: " + "; ".join(stranded)
                ) from error
            raise
    return notes
