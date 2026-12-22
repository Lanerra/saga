"""Copy a verified opening without sharing a database, checkpoint or writable file."""

from typing import TYPE_CHECKING

from pydantic import Field

from .content import ContentManager, decode
from .names import MentionRule
from .story import Book, Digest, Record, Reference, Review, ScenePlan, checksum

if TYPE_CHECKING:
    from .library import Library


class OpeningChapter(Record):
    mention_rule: MentionRule = "legacy"
    plan: ScenePlan
    scenes: list[str] = Field(min_length=1, max_length=12)
    revision: int = Field(ge=0)
    author_approved: bool
    review: Review
    references: list[Reference]
    manuscript: Digest


class Opening(Record):
    parent: Digest
    book: Book
    chapters: list[OpeningChapter] = Field(min_length=1, max_length=119)


def create_branch(parent: "Library", destination: ContentManager, after: int) -> None:
    if not 1 <= after <= min(len(parent.accepted), 119):
        raise ValueError("Select an accepted chapter and leave room for a continuation")
    files = parent.files
    if destination.root.is_relative_to(files.root):
        raise ValueError("Put the branch outside the original project")
    book = parent.project.book
    opening = Opening(
        parent=parent.accepted[after - 1].digest,
        book=book,
        chapters=[
            OpeningChapter(
                mention_rule=chapter.mention_rule,
                plan=files.get(ScenePlan, chapter.plan),
                scenes=[files.text(item) for item in chapter.scenes],
                revision=chapter.revision,
                author_approved=chapter.author_approved,
                review=chapter.review,
                references=chapter.references,
                manuscript=chapter.manuscript,
            )
            for chapter in parent.accepted[:after]
        ],
    )
    candidate = book.model_copy(update={"branch": opening.digest})
    destination.create()
    with destination.lock():
        destination.write("branch.json", opening.encode())
        destination.write("book.json", candidate.model_dump_json(indent=2).encode())


def read_opening(files: ContentManager, book: Book) -> list[OpeningChapter]:
    if book.branch is None:
        if files.path("branch.json").exists():
            raise ValueError("Restore the opening reference in book.json")
        return []
    data = files.read("branch.json")
    if checksum(data) != book.branch:
        raise ValueError("Branch opening checksum mismatch")
    opening = decode(Opening, data)
    count = len(opening.chapters)
    if len(book.outline.chapters) <= count:
        raise ValueError("Add a chapter after the copied opening before approval")
    original = opening.book
    expected = original.model_copy(
        update={
            "branch": book.branch,
            "target_words": book.target_words,
            "length_unit": book.length_unit,
            "outline": original.outline.model_copy(
                update={
                    "title": book.outline.title,
                    "chapters": [
                        *original.outline.chapters[:count],
                        *book.outline.chapters[count:],
                    ],
                }
            ),
        }
    )
    if book != expected:
        raise ValueError("Only the title, word target and chapters after the opening can change")
    return opening.chapters
