"""One SQLite ledger and immutable content per book, shared with the workflow checkpoints."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from .branch import read_opening
from .content import ContentManager, decode
from .memory import Selection, excerpt_ranges
from .story import (
    Assessment,
    Book,
    Project,
    Publication,
    Review,
    SceneChapter,
    ScenePlan,
    check_embedding,
    checksum,
)

DATABASE = "saga.sqlite"


def chapter_path(number: int) -> str:
    return f"chapters/{number:03d}.md"


def manuscript(book: Book, number: int, scenes: list[str]) -> bytes:
    heading = f"## {number}. {book.outline.chapters[number - 1].title}"
    return (heading + "\n\n" + "\n\n* * *\n\n".join(scenes)).encode()


def database_path(files: ContentManager) -> Path:
    database = files.path(DATABASE)
    for suffix in ("-wal", "-shm", "-journal"):
        files.path(DATABASE + suffix)
    if not database.exists() and (
        any(files.root.glob(f"{DATABASE}-*"))
        or any((files.root / name).exists() for name in ("work", "chapters", "exports"))
    ):
        raise ValueError("Existing project data found. Restore the original saga.sqlite.")
    return database


def approve(files: ContentManager, project: Project) -> None:
    if database_path(files).exists():
        raise FileExistsError("Project already approved. Resume without --from-candidate.")
    if decode(Book, files.read("book.json")) != project.book:
        raise ValueError("The book changed during approval")
    if decode(Project, project.encode()) != project:
        raise ValueError("The approved project must round-trip through storage")
    read_opening(files, project.book)
    with closing(sqlite3.connect(":memory:")) as database:
        database.executescript("""
            CREATE TABLE project (digest TEXT PRIMARY KEY, document TEXT NOT NULL) STRICT;
            CREATE TABLE publication (
                number INTEGER PRIMARY KEY, digest TEXT UNIQUE NOT NULL,
                accepted INTEGER NOT NULL CHECK (accepted IN (0, 1))
            ) STRICT;
        """)
        database.execute(
            "INSERT INTO project VALUES (?, ?)", (project.digest, project.encode().decode())
        )
        database.commit()
        files.write(DATABASE, database.serialize())
    # The work directory marks database loss. Approval must be durable before it exists.
    files.start_work()


class Library:
    """Hold the project directory lock while working with this accepted prefix."""

    def __init__(self, files: ContentManager, database: sqlite3.Connection) -> None:
        self.files = files
        self.database = database
        [(digest, document)] = database.execute("SELECT digest, document FROM project")
        self.project = decode(Project, document)
        if self.project.digest != digest:
            raise ValueError("Approval checksum mismatch")
        if decode(Book, files.read("book.json")) != self.project.book:
            raise ValueError("book.json differs from the approved plan")
        self.opening = read_opening(files, self.project.book)
        self.accepted: list[Publication] = []
        self.words = 0
        self.pending: Publication | None = None
        self.preview: str | None = None
        if database.execute("SELECT 1 FROM sqlite_master WHERE name='preview'").fetchone():
            row = database.execute("SELECT digest FROM preview").fetchone()
            if row:
                self.preview = row[0]
        rows = database.execute("SELECT number, digest, accepted FROM publication ORDER BY number")
        for number, digest, accepted in rows:
            chapter = files.get(Publication, digest)
            if chapter.number != number or self.pending:
                raise ValueError("Inconsistent local chapter sequence")
            body = self.verify(chapter)
            if accepted:
                if files.read(chapter_path(number)) != body:
                    raise ValueError(f"Accepted chapter {number} checksum mismatch")
                self._record(chapter)
            else:
                self.pending = chapter

    def _record(self, chapter: Publication) -> None:
        self.words += sum(
            self.project.book.measure(self.files.text(item)) for item in chapter.scenes
        )
        self.accepted.append(chapter)

    @property
    def previous(self) -> str | None:
        return self.accepted[-1].digest if self.accepted else None

    def assessment(self, number: int, digest: str) -> Assessment:
        chapter = self.project.book.outline.chapters[number - 1]
        return self.files.get(Assessment if isinstance(chapter, SceneChapter) else Review, digest)

    def check_destination(self, number: int) -> None:
        path = self.files.path(chapter_path(number))
        if path.exists() and (
            not self.pending
            or self.pending.number != number
            or checksum(path.read_bytes()) != self.pending.manuscript
        ):
            raise FileExistsError(f"Unaccepted manuscript already exists at {path}")

    def verify(self, chapter: Publication) -> bytes:
        book = self.project.book
        if (
            chapter.project != self.project.digest
            or chapter.previous != self.previous
            or chapter.number != len(self.accepted) + 1
            or chapter.number > len(book.outline.chapters)
        ):
            raise ValueError("Chapter conflicts with the approved project or accepted history")
        plan = self.files.get(ScenePlan, chapter.plan)
        plan.check(book, chapter.number)
        scenes = [self.files.text(digest) for digest in chapter.scenes]
        planned = isinstance(book.outline.chapters[chapter.number - 1], SceneChapter)
        if not chapter.review.can_accept(book, chapter.number, scenes, chapter.author_approved) or (
            not planned
            and chapter.review.issues
            and chapter.revision < book.revision_limit
            and not chapter.author_approved
        ):
            raise ValueError("Unresolved review findings block publication")
        if chapter.mentions != [
            book.outline.mentions(text, chapter.mention_rule) for text in scenes
        ]:
            raise ValueError("Entity mentions do not match the manuscript")
        if planned or "coverage" in chapter.review.model_fields_set:
            if (
                chapter.review.checked(
                    book, chapter.number, plan, scenes, rule=chapter.mention_rule
                )
                != chapter.review
            ):
                raise ValueError("Required outcomes block publication")
            Selection(references=chapter.references).check(chapter.number, len(scenes))
            for source in chapter.references:
                if source.paragraph:
                    original_scene = self.accepted[source.number - 1].scenes[source.scene - 1]
                    excerpt_ranges(self.files.text(original_scene), source.paragraph)
        else:
            chapter.review.check(book, chapter.mentions)
        if "scene_embeddings" in chapter.model_fields_set:
            if chapter.viewpoints != [scene.viewpoint for scene in plan.scenes]:
                raise ValueError("Viewpoints differ from the reviewed plan")
            count = len(scenes) if self.project.dimensions else 0
            if chapter.embedding or len(chapter.scene_embeddings) != count:
                raise ValueError("Scene embeddings do not match the manuscript")
            for vector in chapter.scene_embeddings:
                check_embedding(vector, self.project.dimensions)
        else:
            check_embedding(chapter.embedding, self.project.dimensions)
        body = manuscript(book, chapter.number, scenes)
        if checksum(body) != chapter.manuscript:
            raise ValueError("Prepared manuscript checksum mismatch")
        if chapter.number <= len(self.opening):
            original = self.opening[chapter.number - 1]
            if (
                chapter.mention_rule != original.mention_rule
                or chapter.manuscript != original.manuscript
                or chapter.plan != original.plan.digest
                or chapter.review != original.review
                or chapter.revision != original.revision
                or chapter.author_approved != original.author_approved
                or chapter.references != original.references
            ):
                raise ValueError("Chapter differs from the copied opening")
        return body

    def save_preview(self, digest: str) -> None:
        with self.database:
            self.database.execute(
                "CREATE TABLE IF NOT EXISTS preview (digest TEXT NOT NULL) STRICT"
            )
            self.database.execute("DELETE FROM preview")
            self.database.execute("INSERT INTO preview VALUES (?)", (digest,))
        self.preview = digest

    def stage(self, chapter: Publication) -> None:
        if self.pending:
            raise ValueError("A chapter is already awaiting publication")
        if chapter.number > len(self.opening) and not chapter.review.coverage:
            raise ValueError("A new chapter needs outcome evidence")
        self.verify(chapter)
        with self.database:
            self.database.execute(
                "INSERT INTO publication VALUES (?, ?, 0)",
                (chapter.number, self.files.put(chapter)),
            )
            if self.preview:
                self.database.execute("DELETE FROM preview")
        self.preview = None
        self.pending = chapter

    def accept(self, chapter: Publication) -> None:
        if chapter != self.pending:
            raise ValueError("Only the exact prepared chapter may be accepted")
        self.files.write(chapter_path(chapter.number), self.verify(chapter))
        with self.database:
            result = self.database.execute(
                "UPDATE publication SET accepted=1 WHERE number=? AND digest=? AND accepted=0",
                (chapter.number, chapter.digest),
            )
            if result.rowcount != 1:
                raise ValueError("Prepared chapter changed before acceptance")
        self._record(chapter)
        self.pending = None

    def export(self) -> Path:
        outline = self.project.book.outline
        if len(self.accepted) != len(outline.chapters):
            raise ValueError("Finish every chapter before exporting")
        parts = [f"# {outline.title}".encode()]
        for chapter in self.accepted:
            body = self.files.read(chapter_path(chapter.number))
            if checksum(body) != chapter.manuscript:
                raise ValueError("Accepted manuscript checksum mismatch")
            parts.append(body)
        return self.files.write("exports/novel_full.md", b"\n\n".join(parts) + b"\n")


@contextmanager
def open_library(files: ContentManager, *, writable: bool = False) -> Iterator[Library]:
    path = database_path(files)
    if not path.exists():
        raise FileNotFoundError("Missing saga.sqlite. Approve a fresh book with --from-candidate.")
    mode = "rw" if writable else "ro"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True)) as database:
        yield Library(files, database)
