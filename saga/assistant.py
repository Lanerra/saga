"""Discussion, proposed text edits and read-only questions about accepted prose."""

import json
from copy import deepcopy
from dataclasses import dataclass

from pydantic import Field

from .content import ContentManager
from .editing import Change, Form, Path, text_fields
from .library import open_library
from .memory import Passage, find_phrase, recall
from .model import Model
from .story import Book, Record, Text


class Answer(Record):
    answer: str = Field(min_length=1, max_length=8000, pattern=r"\S")


class Suggestion(Record):
    field: str
    value: str = Field(min_length=1, max_length=16000, pattern=r"\S")


class ProposalReply(Answer):
    edits: list[Suggestion] = Field(max_length=100)


class Exchange(Record):
    question: Text
    answer: str


@dataclass(frozen=True)
class Response:
    exchange: Exchange
    changes: list[Change]
    sources: list[Passage]


def writable(path: Path, opening: int) -> bool:
    if path in {("premise",), ("style",), ("outline", "style"), ("outline", "setting")}:
        return not opening
    if path == ("outline", "title"):
        return True
    if path[:2] == ("outline", "entities"):
        return not opening and path[-1] == "description"
    if path[:2] == ("outline", "chapters"):
        return (
            isinstance(path[2], int)
            and path[2] >= opening
            and path[-1]
            in {"title", "action", "start", "turn", "place", "viewpoint", "beat", "outcome"}
        )
    return False


def revised(form: Form, changes: list[Change]) -> Form:
    result = deepcopy(form)
    for change in changes:
        change.apply(result)
    if "outline" in result:
        Book.model_validate(result)
    elif len(result["style"]) > 2000 or "\n" in result["style"] or "\r" in result["style"]:
        raise ValueError("Use a single line of at most 2,000 characters for style.")
    return result


async def passages(files: ContentManager, model: Model, question: str) -> tuple[str, list[Passage]]:
    with files.lock(), open_library(files) as library:
        approved = model.settings.for_book(library.project.services)
        if approved is None:
            raise ValueError("Restore this book’s approved connections before asking about it.")
        history = list(library.accepted)
        title = library.project.book.outline.title
        names = library.project.book.outline.mentions(question)
    hits = find_phrase(files, history, question)
    if not hits and history:
        if model.settings.dimensions:
            hits = await recall(files, history, question, Model(approved, model.client))
        elif names:
            hits = find_phrase(files, history, names[0])
    return title, hits


def citation(item: Passage) -> str:
    return f"Chapter {item.number}, scene {item.scene}, paragraph {item.paragraph}"


async def ask(
    model: Model,
    question: str,
    conversation: list[Exchange],
    form: Form,
    *,
    opening: int = 0,
    files: ContentManager | None = None,
) -> Response:
    question = Exchange(question=question, answer="").question
    context: Form = {
        "recent": [turn.model_dump() for turn in conversation[-4:]],
        "question": question,
    }
    sources: list[Passage] = []
    changes: list[Change] = []
    if files:
        title, sources = await passages(files, model, question)
        context.update(title=title, excerpts={citation(hit): hit.text for hit in sources})
        instructions = (
            "Discuss the author's question about this book. Ground factual claims only in the "
            "supplied excerpts. Cite chapter, scene and paragraph. Say when the evidence is "
            "missing. Clearly distinguish creative suggestions from what happened in the story."
        )
        reply: Answer = await model.structured(
            instructions + "\n" + json.dumps(context, ensure_ascii=False),
            Answer,
            Answer.model_json_schema(),
        )
    else:
        fields = {
            ".".join(map(str, path)): (path, value)
            for path, value in text_fields(form).items()
            if writable(path, opening)
        }
        if not fields:
            raise ValueError("There are no available fields.")
        context["current"] = form
        instructions = (
            "Help the author brainstorm. Answer conversationally. Return edits=[] for discussion. "
            "When asked to revise, propose only necessary changes as complete replacement strings "
            "for existing field paths (zero-based indices, e.g. outline.chapters.0.scenes.0.turn). "
            "Preserve other details. Use existing place and narrator names. Never claim changes "
            "were applied. The current form takes precedence over earlier discussion."
        )
        schema = ProposalReply.model_json_schema()
        schema["$defs"]["Suggestion"]["properties"]["field"]["enum"] = list(fields)
        proposal = await model.structured(
            instructions + "\n" + json.dumps(context, ensure_ascii=False), ProposalReply, schema
        )
        for edit in proposal.edits:
            if edit.field not in fields:
                raise ValueError(
                    "The writer suggested an unavailable or duplicate field. Try a narrower request."
                )
            path, before = fields.pop(edit.field)
            if before != edit.value:
                changes.append(Change(path, before, edit.value))
        reply = proposal
    return Response(Exchange(question=question, answer=reply.answer), changes, sources)
