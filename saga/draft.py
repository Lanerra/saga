"""One chapter's saved work and the author's decisions at a review pause."""

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import Field

from .library import Library
from .memory import Selection
from .names import MentionRule
from .story import (
    Assessment,
    Digest,
    Finding,
    Record,
    Reference,
    Review,
    SceneChapter,
    ScenePlan,
    literal_findings,
)

type Action = Literal["generate", "preview", "accept", "revise"]


class Revision(Finding):
    redraft: bool = False


class Replacement(Record):
    scene: int = Field(ge=1)
    old: str = Field(min_length=1, max_length=16000)
    new: str = Field(max_length=16000)

    def apply(self, text: str) -> str:
        if self.old not in text or text.find(self.old) != text.rfind(self.old):
            raise ValueError("The passage must occur exactly once in the selected scene")
        changed = text.replace(self.old, self.new, 1)
        if not changed.strip() or changed == text:
            raise ValueError("The replacement must produce a different, nonempty scene")
        return changed


class Draft(Record):
    project: Digest
    number: int = Field(ge=1)
    history: list[int] = Field(default_factory=list)
    selection: Digest | None = None
    preview: bool = False
    manual: bool = False
    plan: Digest | None = None
    scenes: list[Digest] = Field(default_factory=list)
    review: Digest | None = None
    mention_rule: MentionRule = "legacy"
    revision: int = Field(default=0, ge=0)
    originals: list[Digest] = Field(default_factory=list)
    feedback: Digest | None = None
    redraft: bool = False

    def checked_review(self, library: Library, plan: ScenePlan, scenes: list[str]) -> Assessment:
        if not self.review:
            raise ValueError("Missing chapter review")
        assessment = library.assessment(self.number, self.review)
        book = library.project.book
        if isinstance(assessment, Review):
            return assessment.checked(book, self.number, plan, scenes, rule=self.mention_rule)
        return assessment.checked(book, self.number, plan, scenes)

    def repairs(self, library: Library, digest: str, scenes: list[str]) -> list[Finding]:
        book = library.project.book
        chapter = book.outline.chapters[self.number - 1]
        if isinstance(chapter, SceneChapter) and book.quality == "author":
            return literal_findings(chapter, [library.files.text(item) for item in scenes])
        return library.assessment(self.number, digest).issues

    def stalled(self, library: Library) -> bool:
        if self.manual or not self.review or not self.feedback:
            return False
        if isinstance(library.assessment(self.number, self.review), Review):
            return False
        before = self.repairs(library, self.feedback, self.originals)
        after = self.repairs(library, self.review, self.scenes)
        return self.scenes == self.originals or len(after) >= len(before)

    def sources(self, library: Library) -> Selection:
        if (self.project, self.number) != (library.project.digest, len(library.accepted) + 1):
            raise ValueError("Checkpoint belongs to another chapter or project")
        if self.selection:
            result = library.files.get(Selection, self.selection)
        else:
            result = Selection(
                references=[
                    Reference(number=number, scene=1, similarity=None) for number in self.history
                ]
            )
        result.check(self.number, library.project.book.scenes_per_chapter)
        return result


async def finish_draft(
    library: Library,
    flow: CompiledStateGraph[Draft],
    number: int,
    command: Action,
    note: Finding | Replacement | None,
) -> Draft | None:
    project = library.project
    config: RunnableConfig = {
        "configurable": {"thread_id": f"{project.identity}/{number}"},
        "recursion_limit": 128,
    }
    snapshot = await flow.aget_state(config)
    if not snapshot.values:
        if library.preview:
            raise ValueError("Missing checkpoint for the held draft")
        initial = Draft(project=project.digest, number=number, preview=command == "preview")
        await flow.ainvoke(initial, config, durability="sync")
    else:
        saved = Draft.model_validate(snapshot.values)
        if (saved.project, saved.number) != (project.digest, number):
            raise ValueError("Checkpoint belongs to another chapter or project")
        if command in {"accept", "revise"}:
            if not snapshot.interrupts or saved.digest != library.preview:
                raise ValueError("The draft has unfinished work. Resume with generate.")
            if library.files.get(Draft, saved.digest) != saved:
                raise ValueError("The draft differs from the last checkpoint")
        if saved.review and not library.assessment(number, saved.review).coverage:
            # Older checkpoints have no paragraph evidence. Review the saved prose once.
            await flow.aupdate_state(config, {"review": None}, as_node="write_scene")
            await flow.ainvoke(None, config, durability="sync")
        elif snapshot.interrupts:
            if command == "accept":
                return saved
            if command == "generate" and saved.stalled(library) and saved.digest == library.preview:
                raise ValueError(
                    "No progress on automatic review. Use status --draft, revise or accept."
                )
            if command == "generate" and (
                saved.preview or isinstance(project.book.outline.chapters[number - 1], SceneChapter)
            ):
                if saved.digest == library.preview:
                    raise ValueError("Draft awaits your decision. Use accept or revise.")
                # An interruption can precede publication of the offline preview.
                library.save_preview(library.files.put(saved))
                return None
            if command == "preview" and not saved.preview:
                await flow.aupdate_state(config, {"preview": True}, as_node="review_chapter")
                await flow.ainvoke(None, config, durability="sync")
            elif isinstance(note, Replacement):
                edited = saved.scenes.copy()
                text = library.files.text(edited[note.scene - 1])
                edited[note.scene - 1] = library.files.put(note.apply(text))
                await flow.aupdate_state(
                    config,
                    {
                        "scenes": edited,
                        "originals": saved.scenes,
                        "revision": saved.revision + 1,
                        "review": None,
                        "feedback": None,
                        "redraft": False,
                        "manual": True,
                        "preview": True,
                    },
                    as_node="write_scene",
                )
                await flow.ainvoke(None, config, durability="sync")
            elif command != "preview":
                decision = Command[str](resume=note.model_dump() if note else True)
                await flow.ainvoke(decision, config, durability="sync")
        elif snapshot.tasks:
            # Successful pending writes can hide a task from snapshot.next.
            hold = Command[str](update={"preview": True}) if command == "preview" else None
            await flow.ainvoke(hold, config, durability="sync")
    snapshot = await flow.aget_state(config)
    if command == "preview" and not snapshot.tasks:
        # The author may request a hold when resuming an automatic run.
        await flow.aupdate_state(config, {"preview": True}, as_node="review_chapter")
        await flow.ainvoke(None, config, durability="sync")
        snapshot = await flow.aget_state(config)
    draft = Draft.model_validate(snapshot.values)
    if snapshot.interrupts:
        library.save_preview(library.files.put(draft))
        if draft.preview or command == "preview":
            return None
        if draft.stalled(library):
            raise ValueError(
                "No progress on automatic review. Use status --draft, revise or accept."
            )
        if isinstance(project.book.outline.chapters[number - 1], SceneChapter):
            raise ValueError(
                f"Chapter {number} awaits the author. Read status --draft --explain. "
                "Use revise or, if permitted, accept."
            )
        reason = "Strict review" if project.book.quality == "strict" else "Required outcome"
        raise ValueError(
            f"{reason} blocked chapter {number}. Inspect with status --draft. "
            "Run generate again for another revision or use revise for a specific scene."
        )
    if snapshot.tasks:
        raise ValueError("Chapter workflow has unfinished steps")
    return draft
