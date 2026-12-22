"""Bounded undo for saved proposals. book.json remains authoritative."""

from pydantic import Field

from .branch import read_opening
from .content import ContentManager, decode, replace_private
from .library import database_path
from .story import Book, Digest, Proposal, Record, checksum

FILE = "plan-history.json"


class History(Record):
    current: Digest
    past: list[Proposal] = Field(default_factory=list, max_length=20)
    future: list[Proposal] = Field(default_factory=list, max_length=20)


def editable(files: ContentManager) -> Proposal:
    if database_path(files).exists():
        raise ValueError("An approved plan cannot be changed. Start a branch instead.")
    return decode(Proposal, files.read("book.json"))


def plan_checksum(plan: Proposal) -> str:
    # Plans without an explicit unit have always measured words.
    exclude = {"length_unit"} if plan.length_unit == "words" else set()
    return checksum(plan.model_dump_json(exclude=exclude).encode())


def history(files: ContentManager, plan: Proposal) -> History:
    current = plan_checksum(plan)
    if files.path(FILE).exists():
        saved = decode(History, files.read(FILE))
        if saved.current == current:
            return saved
    return History(current=current)


def store(
    files: ContentManager, plan: Proposal, past: list[Proposal], future: list[Proposal]
) -> None:
    if plan.branch:
        read_opening(files, Book.model_validate(plan.model_dump()))
    elif files.path("branch.json").exists():
        raise ValueError("Restore the opening reference in book.json")
    saved = History(current=plan_checksum(plan), past=past[-20:], future=future)
    # A failed second write leaves a mismatched history, never a stale undo.
    replace_private(files.path(FILE), saved.model_dump_json().encode())
    replace_private(files.path("book.json"), plan.model_dump_json(indent=2).encode())


def save_plan(files: ContentManager, original: Proposal, edited: Proposal) -> Book:
    with files.lock():
        current = editable(files)
        if current.model_dump() != original.model_dump():
            raise ValueError("The plan changed. Reopen the book before editing.")
        book = Book.model_validate(edited.model_dump())
        if current.model_dump() != book.model_dump():
            store(files, book, [*history(files, current).past, current], [])
        return book


def step(files: ContentManager, *, redo: bool) -> None:
    with files.lock():
        plan = editable(files)
        saved = history(files, plan)
        source = saved.future if redo else saved.past
        if not source:
            raise ValueError("No matching saved edit in that direction.")
        if redo:
            store(files, source[-1], [*saved.past, plan], source[:-1])
        else:
            store(files, source[-1], source[:-1], [*saved.future, plan])
