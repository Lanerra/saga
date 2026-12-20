"""Project the sealed history into a small set of cited changes and source passages."""

import math
from collections import Counter
from dataclasses import dataclass
from functools import cache

from .content import ContentManager
from .model import Model
from .story import Book, Fact, Outline, Publication, Record, Reference, SceneChapter, paragraphs


class Selection(Record):
    references: list[Reference]

    def check(self, number: int, scenes: int) -> None:
        history = [item.number for item in self.references]
        if (
            len(history) > 3
            or any(index >= number for index in history)
            or len(set(history)) != len(history)
            or (number > 1 and history[:1] != [number - 1])
            or any(item.scene > scenes for item in self.references)
        ):
            raise ValueError("Graph context does not match the accepted history")


@dataclass(frozen=True)
class Change:
    chapter: int
    fact: Fact

    @property
    def key(self) -> tuple[str, ...]:
        fact = self.fact
        if fact.kind == "time":
            return (fact.kind,)
        if fact.kind == "location":
            return fact.kind, fact.subject
        if fact.kind == "possession":
            return fact.kind, fact.target
        return fact.kind, fact.subject, fact.target

    def passage(self, files: ContentManager, history: list[Publication]) -> str:
        chapter = history[self.chapter - 1]
        scene = files.text(chapter.scenes[self.fact.scene - 1])
        return paragraphs(scene)[self.fact.paragraph - 1]


def changes(history: list[Publication]) -> list[Change]:
    return [
        Change(chapter.number, fact)
        for chapter in history
        for fact in sorted(chapter.review.facts, key=lambda item: (item.scene, item.paragraph))
        if fact.paragraph
    ]


def current(history: list[Publication]) -> list[Change]:
    latest = {change.key: change for change in changes(history)}
    return sorted(
        latest.values(), key=lambda item: (item.chapter, item.fact.scene, item.fact.paragraph)
    )


def relevant(history: list[Publication], focus: set[str]) -> list[Change]:
    def priority(change: Change) -> int:
        fact = change.fact
        if fact.kind == "time":
            return 3
        if fact.subject in focus or fact.target in focus:
            return 2
        return int(fact.kind in {"promise", "conflict"})

    return sorted(current(history), key=priority)[-12:]


def source_passage(catalog: Outline, focus: set[str], text: str) -> str:
    """Favor a paragraph with a distinctive name. Keep a semantic hit without any names."""
    matches = {
        line: focus.intersection(catalog.mentions(line))
        for line in paragraphs(text)
        if len(line) <= 700
    }
    frequency = Counter(name for names in matches.values() for name in names)
    if frequency:
        return max(matches, key=lambda line: sum(1 / frequency[name] for name in matches[line]))
    return text if len(text) <= 1400 else text[:700] + " […] " + text[-700:]


def chapter_names(book: Book, number: int) -> list[str]:
    chapter = book.outline.chapters[number - 1]
    if isinstance(chapter, SceneChapter):
        focus = focus_names(book, number)
        return [name for name in book.outline.names() if name in focus]
    return book.outline.mentions(chapter.beat)


def focus_names(book: Book, number: int) -> set[str]:
    chapter = book.outline.chapters[number - 1]
    if isinstance(chapter, SceneChapter):
        return set(book.outline.mentions(chapter.beat)).union(
            {name for scene in chapter.scenes for name in (scene.viewpoint, scene.place)}
        )
    return set(book.outline.mentions(book.premise + "\n" + chapter.beat))


@dataclass(frozen=True)
class Passage:
    number: int
    scene: int
    paragraph: int
    text: str


def cosine(left: list[float], right: list[float]) -> float:
    return math.sumprod(left, right) / (math.hypot(*left) * math.hypot(*right))


async def rank_passages(
    model: Model, vector: list[float], passages: list[Passage]
) -> list[Passage]:
    vectors = await model.embed_passages([item.text for item in passages])
    scored = zip(passages, vectors, strict=True)
    return [
        item for item, _ in sorted(scored, key=lambda pair: cosine(vector, pair[1]), reverse=True)
    ]


def scene_passages(number: int, scene: int, text: str) -> list[Passage]:
    return [Passage(number, scene, index, line) for index, line in enumerate(paragraphs(text), 1)]


def find_phrase(files: ContentManager, history: list[Publication], query: str) -> list[Passage]:
    """Find original lines, never generated answers or unfinished scenes."""
    if not query.strip() or len(query) > 2000:
        raise ValueError("Give a nonblank search of at most 2000 characters")
    if not history:
        return []
    phrase = query.casefold()
    literal: list[Passage] = []
    for chapter in history:
        for scene, digest in enumerate(chapter.scenes, 1):
            text = files.text(digest)
            if phrase in text.casefold():
                literal.extend(
                    item
                    for item in scene_passages(chapter.number, scene, text)
                    if phrase in item.text.casefold()
                )
                if len(literal) >= 5:
                    return literal[:5]
    return literal


async def recall(
    files: ContentManager, history: list[Publication], query: str, model: Model
) -> list[Passage]:
    """Rank the original paragraphs of the closest accepted scenes."""
    vector = await model.embed(query)
    if not vector:
        raise ValueError("Semantic search needs the approved embedding service")
    scenes = []
    for chapter in history:
        for scene, digest in enumerate(chapter.scenes, 1):
            stored = (
                chapter.scene_embeddings[scene - 1]
                if chapter.scene_embeddings
                else chapter.embedding
            )
            scenes.append((cosine(vector, stored), chapter.number, scene, digest))
    passages = [
        item
        for _, number, scene, digest in sorted(scenes, reverse=True)[:8]
        for item in scene_passages(number, scene, files.text(digest))
    ]
    return (await rank_passages(model, vector, passages))[:5]


SCENE_CHARACTERS = 2400


async def select_passages(
    files: ContentManager,
    history: list[Publication],
    references: list[Reference],
    model: Model,
    vector: list[float],
) -> list[Reference]:
    result = []
    for source in references:
        text = files.text(history[source.number - 1].scenes[source.scene - 1])
        if len(text) > SCENE_CHARACTERS and vector:
            options = scene_passages(source.number, source.scene, text)
            best = (await rank_passages(model, vector, options))[0]
            source = source.model_copy(update={"paragraph": best.paragraph})
        result.append(source)
    return result


def paragraph_ranges(text: str) -> list[tuple[int, int]]:
    """Offsets of the same nonblank lines numbered by paragraphs()."""
    ranges = []
    start = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            ranges.append((start + len(line) - len(line.lstrip()), start + len(line.rstrip())))
        start += len(line)
    return ranges


def excerpt_ranges(text: str, paragraph: int | None) -> list[tuple[int, int]]:
    start, end = 0, len(text)
    if paragraph is not None:
        lines = paragraph_ranges(text)
        if not 1 <= paragraph <= len(lines):
            raise ValueError("Selected paragraph is missing from the accepted scene")
        start, end = lines[paragraph - 1]
        if paragraph > 1 and end - lines[paragraph - 2][0] <= SCENE_CHARACTERS:
            start = lines[paragraph - 2][0]
        if paragraph < len(lines) and lines[paragraph][1] - start <= SCENE_CHARACTERS:
            end = lines[paragraph][1]
    if end - start <= SCENE_CHARACTERS:
        return [(start, end)]
    half = SCENE_CHARACTERS // 2
    return [(start, start + half), (end - half, end)]


def manuscript_context(
    files: ContentManager,
    history: list[Publication],
    references: list[Reference],
    focus: set[str],
) -> str:
    """Reconstruct the writer's passages in original order, merging overlapping excerpts."""

    @cache
    def text(number: int, scene: int) -> str:
        return files.text(history[number - 1].scenes[scene - 1])

    sources: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for source in references:
        key = (source.number, source.scene)
        sources[key] = excerpt_ranges(text(*key), source.paragraph)
    if history:
        key = (len(history), len(history[-1].scenes))
        end = len(text(*key))
        sources.setdefault(key, []).append((max(0, end - 1500), end))

    size = sum(end - start for group in sources.values() for start, end in group)
    count = len(sources)
    for change in reversed(changes(history)):
        fact = change.fact
        if fact.subject not in focus and fact.target not in focus and fact.kind != "time":
            continue
        key = (change.chapter, fact.scene)
        start, end = paragraph_ranges(text(*key))[fact.paragraph - 1]
        if size + end - start > 11000 or any(
            left <= start and end <= right for left, right in sources.get(key, [])
        ):
            continue
        sources.setdefault(key, []).append((start, end))
        size += end - start
        count += 1
        if count >= 12:
            break

    result = []
    for (number, scene), ranges in sorted(sources.items()):
        merged: list[tuple[int, int]] = []
        for start, end in sorted(ranges):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        passage = " […] ".join(text(number, scene)[start:end] for start, end in merged)
        viewpoints = history[number - 1].viewpoints
        who = f" · viewpoint {viewpoints[scene - 1]}" if viewpoints else ""
        result.append(f"Chapter {number}, scene {scene}{who}\n{passage}")
    return "\n\n".join(result)
