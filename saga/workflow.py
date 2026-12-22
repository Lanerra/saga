"""A checkpointed scene loop per chapter. Graph writes happen only after this loop finishes."""

from collections.abc import Callable
from typing import Protocol

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.constants import END, START
from langgraph.graph.state import StateGraph
from langgraph.types import interrupt
from langsmith import tracing_context

from .author import Author
from .draft import Action, Draft, Replacement, Revision, finish_draft
from .library import Library, database_path, manuscript
from .memory import (
    Selection,
    chapter_names,
    focus_names,
    manuscript_context,
    relevant,
    select_passages,
    source_passage,
)
from .model import Model
from .story import Finding, Publication, Reference, Review, SceneChapter, ScenePlan, checksum


class Graph(Protocol):
    async def open(self, accepted: list[str], pending: str | None) -> None: ...
    async def recall(
        self, before: int, names: list[str], embedding: list[float], limit: int
    ) -> list[Reference]: ...
    async def publish(self, chapter: Publication) -> None: ...


class Writer:
    def __init__(
        self, library: Library, model: Model, graph: Graph, progress: Callable[[str], None]
    ) -> None:
        self.library = library
        self.files = library.files
        self.book = library.project.book
        self.model = model
        self.graph = graph
        self.progress = progress

    def author(self, number: int, selection: Selection) -> Author:
        selection.check(number, self.book.scenes_per_chapter)
        history = self.library.accepted
        focus = focus_names(self.book, number)
        if isinstance(self.book.outline.chapters[number - 1], SceneChapter):
            return Author(
                self.model,
                self.book,
                number,
                [],
                "",
                {},
                accepted_words=self.library.words,
                manuscript=manuscript_context(self.files, history, selection.references, focus),
            )
        ending = self.files.text(history[-1].scenes[-1])[-1500:] if history else ""
        earlier = []
        passages = {}
        for item in sorted(selection.references, key=lambda source: source.number):
            chapter = history[item.number - 1]
            earlier.append(chapter)
            text = self.files.text(chapter.scenes[item.scene - 1])
            passages[item.number] = source_passage(self.book.outline, focus, text)
        return Author(
            self.model,
            self.book,
            number,
            earlier,
            ending,
            passages,
            relevant(history, focus),
            self.library.words,
        )

    async def outline_scenes(self, state: Draft) -> dict[str, object]:
        self.progress(f"Selecting context for chapter {state.number}")
        beat = self.book.outline.chapters[state.number - 1].beat
        names = chapter_names(self.book, state.number)
        vector = await self.model.embed(beat) if state.number > 1 else []
        selection = Selection(
            references=await self.graph.recall(state.number, names, vector, limit=3)
        )
        selection.check(state.number, self.book.scenes_per_chapter)
        if isinstance(self.book.outline.chapters[state.number - 1], SceneChapter):
            selection = Selection(
                references=await select_passages(
                    self.files, self.library.accepted, selection.references, self.model, vector
                )
            )
        plan = await self.author(state.number, selection).plan()
        return {"selection": self.files.put(selection), "plan": self.files.put(plan)}

    async def write_scene(self, state: Draft) -> dict[str, object]:
        if state.plan is None:
            raise ValueError("Missing scene plan")
        plan = self.files.get(ScenePlan, state.plan)
        plan.check(self.book, state.number)
        position = len(state.scenes) + 1
        issues: list[str] = []
        original = ""
        if state.feedback:
            tasks = (
                self.library.assessment(state.number, state.feedback).issues
                if state.manual
                else state.repairs(self.library, state.feedback, state.originals)
            )
            issues = [task.repair for task in tasks if task.scene == position]
            reference = state.originals[position - 1]
            if not issues:
                return {"scenes": [*state.scenes, reference]}
            if not state.redraft:
                original = self.files.text(reference)
        self.progress(f"Writing chapter {state.number}, scene {position}/{len(plan.scenes)}")
        prior = [self.files.text(reference) for reference in state.scenes]
        author = self.author(state.number, state.sources(self.library))
        prose = await author.draft(plan, position, prior, original, issues)
        return {"scenes": [*state.scenes, self.files.put(prose)]}

    def after_scene(self, state: Draft) -> str:
        return (
            "review_chapter" if len(state.scenes) == self.book.scenes_per_chapter else "write_scene"
        )

    async def review_chapter(self, state: Draft) -> dict[str, str]:
        if state.plan is None:
            raise ValueError("Missing scene plan")
        self.progress(f"Reviewing chapter {state.number}")
        plan = self.files.get(ScenePlan, state.plan)
        scenes = [self.files.text(reference) for reference in state.scenes]
        request = None
        if state.feedback:
            previous = self.library.assessment(state.number, state.feedback)
            if state.manual:
                request = previous.issues[-1]
            if state.scenes == state.originals:
                self.progress("The writer returned unchanged text. Consider revise --replace.")
                if not state.manual and not isinstance(previous, Review):
                    return {"review": state.feedback}
        review = await self.author(state.number, state.sources(self.library)).review(
            plan, scenes, request
        )
        return {"review": self.files.put(review), "mention_rule": "script"}

    def after_review(self, state: Draft) -> str:
        if state.review is None:
            raise ValueError("Missing chapter review")
        review = self.library.assessment(state.number, state.review)
        if (
            state.preview
            or review.blocked(self.book)
            or (
                isinstance(review, Review)
                and review.issues
                and state.revision < self.book.revision_limit
            )
        ):
            return "revise"
        return END

    async def revise(self, state: Draft) -> dict[str, object]:
        if state.review is None:
            raise ValueError("Missing chapter review")
        feedback = state.review
        review = self.library.assessment(state.number, feedback)
        manual = False
        redraft = False
        repairs = state.repairs(self.library, feedback, state.scenes)
        if (
            state.manual
            or not repairs
            or state.revision >= self.book.revision_limit
            or (state.preview and not isinstance(review, Review))
            or state.stalled(self.library)
        ):
            decision = interrupt(state.review)
            if decision is not True:
                request = Revision.model_validate(decision)
                redraft = request.redraft
                note = Finding(scene=request.scene, repair=request.repair)
                repairs = [] if redraft else [item for item in repairs if item.scene == note.scene]
                feedback = self.files.put(review.model_copy(update={"issues": [*repairs, note]}))
                manual = True
        self.progress(f"Revising chapter {state.number}, pass {state.revision + 1}")
        return {
            "revision": state.revision + 1,
            "originals": state.scenes,
            "scenes": [],
            "preview": state.preview or manual,
            "manual": manual,
            "redraft": redraft,
            "feedback": feedback,
            "review": None,
        }

    def workflow(self) -> StateGraph[Draft]:
        flow = StateGraph(Draft)
        flow.add_node("outline_scenes", self.outline_scenes)
        flow.add_node("write_scene", self.write_scene)
        flow.add_node("review_chapter", self.review_chapter)
        flow.add_node("revise", self.revise)
        flow.add_edge(START, "outline_scenes")
        flow.add_edge("outline_scenes", "write_scene")
        flow.add_conditional_edges(
            "write_scene", self.after_scene, ["write_scene", "review_chapter"]
        )
        flow.add_conditional_edges("review_chapter", self.after_review, ["revise", END])
        flow.add_edge("revise", "write_scene")
        return flow

    def copy_opening(self, number: int) -> Draft:
        source = self.library.opening[number - 1]
        return Draft(
            project=self.library.project.digest,
            number=number,
            plan=self.files.put(source.plan),
            scenes=[self.files.put(text) for text in source.scenes],
            review=self.files.put(source.review),
            mention_rule=source.mention_rule,
            revision=source.revision,
        )

    async def prepare(self, state: Draft, *, author_approved: bool) -> Publication:
        if not state.plan or not state.review:
            raise ValueError("A complete plan and review are required")
        scenes = [self.files.text(reference) for reference in state.scenes]
        rule = state.mention_rule
        plan = self.files.get(ScenePlan, state.plan)
        if state.number <= len(self.library.opening):
            original = self.library.opening[state.number - 1]
            references = original.references
            author_approved = original.author_approved
            review = original.review
        else:
            selection = state.sources(self.library)
            references = selection.references
            assessment = state.checked_review(self.library, plan, scenes)
            if not assessment.can_accept(self.book, state.number, scenes, author_approved):
                raise ValueError(
                    "Unresolved requirements block acceptance. Inspect with status --draft."
                )
            if isinstance(self.book.outline.chapters[state.number - 1], SceneChapter):
                # Scene briefs record facts at publication, even for a held draft.
                rule = "script"
                self.progress(f"Recording events from chapter {state.number}")
            review = await self.author(state.number, selection).record(plan, scenes, assessment)
        return Publication(
            project=state.project,
            number=state.number,
            previous=self.library.previous,
            manuscript=checksum(manuscript(self.book, state.number, scenes)),
            plan=state.plan,
            scenes=state.scenes,
            mention_rule=rule,
            mentions=[self.book.outline.mentions(text, rule) for text in scenes],
            revision=state.revision,
            review=review,
            author_approved=author_approved,
            references=references,
            viewpoints=[scene.viewpoint for scene in plan.scenes],
            scene_embeddings=[await self.model.embed(event) for event in review.events]
            if self.library.project.dimensions
            else [],
        )

    async def generate(
        self, limit: int, *, command: Action = "generate", note: Finding | Replacement | None = None
    ) -> None:
        library = self.library
        if command in {"accept", "revise"} and not library.preview:
            raise ValueError("No reviewed draft available. Use generate --preview.")
        if command != "revise" and note is not None:
            raise ValueError("Only revise takes editing instructions")
        if command == "revise" and (note is None or note.scene > self.book.scenes_per_chapter):
            raise ValueError("Choose an existing scene and supply revision instructions")
        if command != "generate":
            limit = 1
        pending = library.pending
        await self.graph.open(
            [chapter.digest for chapter in library.accepted], pending.digest if pending else None
        )
        start = len(library.accepted) + 1
        stop = min(
            max(start, len(library.opening) + 1) + limit, len(self.book.outline.chapters) + 1
        )
        if pending and command == "preview":
            stop = start + 1
        if start == stop:
            return
        async with AsyncSqliteSaver.from_conn_string(str(database_path(self.files))) as saver:
            flow = self.workflow().compile(checkpointer=saver)
            for number in range(start, stop):
                library.check_destination(number)
                chapter = library.pending
                if chapter is None:
                    draft: Draft | None
                    if number <= len(library.opening):
                        draft = self.copy_opening(number)
                    else:
                        with tracing_context(enabled=False):
                            draft = await finish_draft(library, flow, number, command, note)
                    if draft is None:
                        self.progress(f"Chapter {number} ready for inspection. Use status --draft.")
                        return
                    chapter = await self.prepare(draft, author_approved=command == "accept")
                    library.stage(chapter)
                library.check_destination(number)
                await self.graph.publish(chapter)
                library.accept(chapter)
                result = "with review findings" if chapter.review.issues else "after review"
                self.progress(f"Accepted chapter {number} {result}")
