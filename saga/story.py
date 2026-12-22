"""The writer's plan, the model's responses and a published chapter."""

import hashlib
import math
import re
import unicodedata
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema, model_validator

from .names import MentionRule, mentions

type LengthUnit = Literal["words", "characters"]

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
# Constrained decoders can force a closing quote mid-word at maxLength.
# Apply length and whitespace checks to the complete reply.
_nonempty_string = WithJsonSchema({"type": "string", "minLength": 1})
Name = Annotated[
    str,
    Field(min_length=1, max_length=120, pattern=r"^\S(?:[^\r\n]*\S)?$"),
    _nonempty_string,
]
Text = Annotated[
    str,
    Field(min_length=1, max_length=2000, pattern=r"\S"),
    _nonempty_string,
]


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def share(total: int, count: int, position: int) -> int:
    """Split a word target exactly, assigning spare words to the first parts."""
    words, remainder = divmod(total, count)
    return words + int(position <= remainder)


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True
    )

    def encode(self) -> bytes:
        """Keep absent fields absent in the immutable record and its checksum."""
        return self.model_dump_json(exclude_unset=True).encode()

    @property
    def digest(self) -> str:
        return checksum(self.encode())


class Entity(Record):
    name: Name
    kind: Literal["character", "place", "object"]
    description: Text


class Requirement(Record):
    scene: int = Field(ge=1, le=12)
    outcome: Text
    phrases_in_order: list[Name] = Field(default_factory=list, max_length=12)

    @property
    def phrase_rule(self) -> str:
        phrases = " → ".join(f"“{phrase}”" for phrase in self.phrases_in_order)
        return f"Use these exact phrases in this scene, in order of first appearance — {phrases}."

    def in_order(self, text: str) -> bool:
        end = 0
        for phrase in self.phrases_in_order:
            position = text.find(phrase)
            if position < end:
                return False
            end = position + len(phrase)
        return True

    @model_validator(mode="after")
    def possible_order(self) -> Self:
        if not self.in_order("\n".join(self.phrases_in_order)):
            raise ValueError("These phrases conflict with their required order of first appearance")
        return self


class Scene(Record):
    viewpoint: Name
    place: Name
    action: Text
    turn: Text


class SceneBrief(Record):
    viewpoint: Name
    place: Name
    start: Text
    action: Text
    turn: Text
    phrases_in_order: list[Name] = Field(default_factory=list, max_length=12)


class SceneChapter(Record):
    title: Name
    scenes: list[SceneBrief] = Field(min_length=1, max_length=12)
    required_phrases: list[Name] = Field(default_factory=list, max_length=24)
    forbidden_phrases: list[Name] = Field(default_factory=list, max_length=24)

    @property
    def beat(self) -> str:
        return " ".join(f"{s.start} {s.action} {s.turn}" for s in self.scenes)

    def goals(self, scenes: int) -> list[Requirement]:
        if len(self.scenes) != scenes:
            raise ValueError("Wrong number of approved scenes")
        result = []
        for position, scene in enumerate(self.scenes, 1):
            result.append(
                Requirement(
                    scene=position, outcome=scene.action, phrases_in_order=scene.phrases_in_order
                )
            )
            result.append(Requirement(scene=position, outcome=scene.turn))
        return result


class Chapter(Record):
    """An existing book with chapter beats and a separate scene plan."""

    title: Name
    beat: Text
    requirements: list[Requirement] = Field(default_factory=list, max_length=24)
    required_phrases: list[Name] = Field(default_factory=list, max_length=24)
    forbidden_phrases: list[Name] = Field(default_factory=list, max_length=24)

    def goals(self, scenes: int) -> list[Requirement]:
        return self.requirements or [Requirement(scene=scenes, outcome=self.beat)]


class Outline(Record):
    title: Name
    style: Text
    setting: Text
    entities: list[Entity] = Field(min_length=2, max_length=80)
    viewpoints: list[Name] = Field(min_length=1, max_length=80)
    chapters: list[Chapter | SceneChapter] = Field(min_length=1, max_length=120)

    def check_catalog(self) -> None:
        if len({entity.name.casefold() for entity in self.entities}) != len(self.entities):
            raise ValueError("Give every entity a distinct name")
        if not {"character", "place"} <= {entity.kind for entity in self.entities}:
            raise ValueError("The outline needs at least one character and one place")
        viewpoints = set(self.viewpoints)
        if len(viewpoints) != len(self.viewpoints) or not viewpoints.issubset(
            self.names("character")
        ):
            raise ValueError("List each viewpoint once, using the exact name of a character")
        for chapter in self.chapters:
            if isinstance(chapter, SceneChapter):
                for scene in chapter.scenes:
                    if scene.viewpoint not in viewpoints or scene.place not in self.names("place"):
                        raise ValueError("Each scene needs an approved viewpoint and place")

    def names(self, kind: str | None = None) -> list[str]:
        return [entity.name for entity in self.entities if kind is None or entity.kind == kind]

    def mentions(self, text: str, rule: MentionRule = "script") -> list[str]:
        return mentions(self.names(), text, rule)


class Proposal(Record):
    """An editable candidate. Cross-references must resolve before approval."""

    premise: str = Field(min_length=1, max_length=16000, pattern=r"\S")
    outline: Outline
    scenes_per_chapter: int = Field(ge=1, le=12)
    target_words: int = Field(gt=0, le=1_000_000)
    length_unit: LengthUnit = "words"
    revision_limit: int = Field(ge=0, le=5)
    quality: Literal["author", "strict"]
    branch: Digest | None = None


class Book(Proposal):
    @model_validator(mode="after")
    def check_plan(self) -> Self:
        self.outline.check_catalog()
        if self.target_words < len(self.outline.chapters) * self.scenes_per_chapter:
            raise ValueError("Allow at least one word or character per scene")
        for chapter in self.outline.chapters:
            goals = chapter.goals(self.scenes_per_chapter)
            numbers = [item.scene for item in goals]
            if sorted(numbers) != numbers or numbers[-1] != self.scenes_per_chapter:
                raise ValueError("Order chapter requirements by scene and include the final scene")
            required = [*chapter.required_phrases]
            for goal in goals:
                required.extend(goal.phrases_in_order)
            for phrase in chapter.forbidden_phrases:
                if any(phrase.casefold() in text.casefold() for text in required):
                    raise ValueError("A required phrase contains a forbidden phrase")
        return self

    def measure(self, text: str) -> int:
        if self.length_unit == "characters":
            return sum(not char.isspace() for char in unicodedata.normalize("NFC", text))
        return len(text.split())

    def scene_words(self, chapter: int, scene: int, written: int | None = None) -> int:
        total = share(self.target_words, len(self.outline.chapters), chapter)
        nominal = share(total, self.scenes_per_chapter, scene)
        if written is None:
            return nominal
        remaining = (len(self.outline.chapters) - chapter + 1) * self.scenes_per_chapter - scene + 1
        target = share(self.target_words - written, remaining, 1)
        # A long opening must still leave enough space for the ending.
        adjustment = nominal // 4
        return max(nominal - adjustment, min(nominal + adjustment, target))


class Project(Record):
    version: Literal[2]
    identity: str
    book: Book
    model: Name
    services: Digest
    dimensions: int = Field(ge=0)

    @model_validator(mode="after")
    def canonical_identity(self) -> Self:
        if str(UUID(self.identity)) != self.identity:
            raise ValueError("Invalid project identity")
        return self


class ScenePlan(Record):
    scenes: list[Scene | SceneBrief] = Field(min_length=1, max_length=12)

    def check(self, book: Book, number: int | None = None) -> None:
        if len(self.scenes) != book.scenes_per_chapter:
            raise ValueError("Wrong number of planned scenes")
        if number is not None:
            chapter = book.outline.chapters[number - 1]
            if isinstance(chapter, SceneChapter) and chapter.scenes != self.scenes:
                raise ValueError("Scene plan differs from the approved scenes")
            if isinstance(chapter, Chapter) and any(
                isinstance(scene, SceneBrief) for scene in self.scenes
            ):
                raise ValueError("Scene plan differs from the approved chapter format")
        for scene in self.scenes:
            if scene.viewpoint not in book.outline.viewpoints:
                raise ValueError("Viewpoint must be one of the approved narrators")
            if scene.place not in book.outline.names("place"):
                raise ValueError("Scene location must be a place from the outline")


class Fact(Record):
    scene: int = Field(ge=1)
    subject: Name
    target: Name
    detail: Text
    kind: Literal[
        "location",
        "condition",
        "possession",
        "knowledge",
        "promise",
        "conflict",
        "time",
        "relationship",
    ] = "relationship"
    paragraph: int = Field(default=0, ge=1)


class Finding(Record):
    scene: int = Field(ge=1)
    repair: Text
    blocking: bool = False
    paragraph: int = Field(default=0, ge=0)


def paragraphs(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def narration_findings(style: str, scenes: list[list[str]]) -> list[Finding]:
    """Flag repeated first-person passages for a reader, never as a literal rule."""
    style = style.casefold()
    if not re.search(r"\bthird[ -]person\b", style) or re.search(r"\b(first|second)\b", style):
        return []
    findings = []
    for position, lines in enumerate(scenes, 1):
        evidence = [
            index
            for index, line in enumerate(lines, 1)
            if re.search(r"\bI\b", line)
            and not re.search(r'["“”‘«»]', line)
            and not line.startswith(("'", "—", "–", "-"))
        ]
        if len(evidence) >= 2:
            findings.append(
                Finding(
                    scene=position,
                    paragraph=evidence[0],
                    blocking=True,
                    repair=(
                        f"Check the narration in paragraphs {evidence[0]} and {evidence[1]}. "
                        "Both use “I” outside apparent dialogue. The plan calls for third person."
                    ),
                )
            )
    return findings


def unassigned_phrases(chapter: Chapter | SceneChapter) -> list[str]:
    if isinstance(chapter, Chapter):
        return chapter.required_phrases
    assigned = [phrase for scene in chapter.scenes for phrase in scene.phrases_in_order]
    return [
        word for word in chapter.required_phrases if not any(word in phrase for phrase in assigned)
    ]


def literal_findings(chapter: Chapter | SceneChapter, scenes: list[str]) -> list[Finding]:
    """The author owns exact wording. These tests do not depend on model judgement."""
    findings = []
    for goal in chapter.goals(len(scenes)):
        if not goal.in_order(scenes[goal.scene - 1]):
            findings.append(Finding(scene=goal.scene, repair=goal.phrase_rule, blocking=True))
    for phrase in unassigned_phrases(chapter):
        if not any(phrase in text for text in scenes):
            findings.append(
                Finding(
                    scene=len(scenes), repair=f"Include the exact words “{phrase}”.", blocking=True
                )
            )
    for phrase in chapter.forbidden_phrases:
        for position, text in enumerate(scenes, 1):
            if phrase.casefold() in text.casefold():
                findings.append(
                    Finding(
                        scene=position,
                        repair=f"Remove every reference to “{phrase}”.",
                        blocking=True,
                    )
                )
    return findings


class SceneEvidence(Record):
    action: int = Field(ge=0)
    end: int = Field(ge=0)


class Reading(Record):
    coverage: list[SceneEvidence] = Field(min_length=1, max_length=12)
    transitions: list[bool] = Field(max_length=11)
    issues: list[Finding] = Field(max_length=12)


class Assessment(Record):
    issues: list[Finding]
    coverage: list[int] = Field(default_factory=list, max_length=24)
    transitions: list[bool] = Field(default_factory=list, max_length=11)

    def blocked(self, book: Book) -> bool:
        return any(issue.blocking or book.quality == "strict" for issue in self.issues)

    def can_accept(self, book: Book, number: int, scenes: list[str], author_approved: bool) -> bool:
        chapter = book.outline.chapters[number - 1]
        if author_approved and book.quality == "author" and isinstance(chapter, SceneChapter):
            return not literal_findings(chapter, scenes)
        return not self.blocked(book)

    def checked(self, book: Book, number: int, plan: ScenePlan, scenes: list[str]) -> Self:
        plan.check(book, number)
        if len(scenes) != len(plan.scenes):
            raise ValueError("Review needs a complete draft of every planned scene")
        chapter = book.outline.chapters[number - 1]
        goals = chapter.goals(len(scenes))
        if len(self.coverage) != len(goals):
            raise ValueError("Review must address every required outcome")
        expected = len(scenes) - 1 if isinstance(chapter, SceneChapter) else 0
        if len(self.transitions) != expected:
            raise ValueError("Review must check each scene transition")
        counts = [len(paragraphs(text)) for text in scenes]
        issues = list(self.issues)
        for issue in issues:
            if issue.scene > len(scenes):
                raise ValueError("Review finding refers to a missing scene")
            if issue.paragraph > counts[issue.scene - 1]:
                raise ValueError("Finding refers to a missing paragraph")
        for goal, paragraph in zip(goals, self.coverage, strict=True):
            if not 0 <= paragraph <= counts[goal.scene - 1]:
                raise ValueError("Outcome evidence refers to a missing paragraph")
            if not paragraph:
                issues.append(Finding(scene=goal.scene, repair=goal.outcome, blocking=True))
        for position, consistent in enumerate(self.transitions, 2):
            if not consistent and not any(
                item.scene == position and item.blocking for item in self.issues
            ):
                issues.append(
                    Finding(
                        scene=position,
                        blocking=True,
                        repair=f"Make the opening follow the ending of scene {position - 1} without contradiction.",
                    )
                )
        issues.extend(literal_findings(chapter, scenes))
        return self.model_copy(update={"issues": list(dict.fromkeys(issues))})


class Account(Record):
    events: list[Text] = Field(min_length=1, max_length=12)
    facts: list[Fact] = Field(max_length=48)

    def check(
        self, book: Book, present: list[list[str]], viewpoints: list[str] | None = None
    ) -> None:
        if len(self.events) != len(present) or len(present) != book.scenes_per_chapter:
            raise ValueError("Review must report one event for every scene")
        for fact in self.facts:
            if fact.scene > len(present):
                raise ValueError("Fact refers to a missing scene")
            if (
                fact.subject not in book.outline.names("character")
                or fact.target not in book.outline.names()
            ):
                raise ValueError("Fact must link a known character to a known entity")
            names = set(present[fact.scene - 1])
            if viewpoints:
                names.add(viewpoints[fact.scene - 1])
            if not {fact.subject, fact.target}.issubset(names):
                raise ValueError("Both names in a fact must appear in the cited scene")


class ChapterRecap(Record):
    """Separate chapter summaries come first in the stored records of beat-based books."""

    summary: Text | None = None


class Review(Assessment, Account, ChapterRecap):
    """One immutable publication record, including its author's review evidence."""

    @property
    def recap(self) -> str:
        return self.summary if self.summary and not self.issues else " ".join(self.events)

    def check(
        self, book: Book, present: list[list[str]], viewpoints: list[str] | None = None
    ) -> None:
        super().check(book, present, viewpoints)
        if any(issue.scene > len(present) for issue in self.issues):
            raise ValueError("Review finding refers to a missing scene")

    def checked(
        self,
        book: Book,
        number: int,
        plan: ScenePlan,
        scenes: list[str],
        *,
        rule: MentionRule = "script",
    ) -> Self:
        review = super().checked(book, number, plan, scenes)
        if isinstance(book.outline.chapters[number - 1], Chapter) and not self.summary:
            raise ValueError("Beat-based chapters require a summary")
        self.check(
            book,
            [book.outline.mentions(text, rule) for text in scenes],
            [scene.viewpoint for scene in plan.scenes],
        )
        counts = [len(paragraphs(text)) for text in scenes]
        for fact in self.facts:
            if not 1 <= fact.paragraph <= counts[fact.scene - 1]:
                raise ValueError("Fact needs a paragraph from the cited scene")
        return review


def check_embedding(vector: list[float], dimensions: int) -> None:
    if len(vector) != dimensions:
        raise ValueError("Embedding does not match the project's vector dimension")
    if vector and not 0 < math.hypot(*vector) < math.inf:
        raise ValueError("Embedding must have a finite, nonzero norm")


class Reference(Record):
    number: int = Field(ge=1)
    scene: int = Field(ge=1)
    similarity: float | None = Field(ge=0, le=1)
    paragraph: int | None = Field(default=None, ge=1)


class Publication(Record):
    project: Digest
    number: int = Field(ge=1)
    previous: Digest | None
    manuscript: Digest
    plan: Digest
    scenes: list[Digest] = Field(min_length=1, max_length=12)
    mention_rule: MentionRule = "legacy"
    mentions: list[list[Name]] = Field(min_length=1, max_length=12)
    revision: int = Field(ge=0)
    review: Review
    author_approved: bool = False
    embedding: list[float] = Field(default_factory=list)
    scene_embeddings: list[list[float]] = Field(default_factory=list)
    viewpoints: list[Name] = Field(default_factory=list)
    references: list[Reference] = Field(default_factory=list, max_length=3)
