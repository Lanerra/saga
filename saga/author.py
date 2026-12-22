"""Prompt inputs for a single chapter, always drawn from the approved plan and earlier work."""

from dataclasses import dataclass, field
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined

from .memory import Change
from .model import Model
from .story import (
    Account,
    Assessment,
    Book,
    Finding,
    LengthUnit,
    Outline,
    Publication,
    Reading,
    Record,
    Review,
    SceneBrief,
    SceneChapter,
    ScenePlan,
    narration_findings,
    paragraphs,
    unassigned_phrases,
)

templates = Environment(
    loader=PackageLoader("saga", "prompts"), undefined=StrictUndefined, trim_blocks=True
)


def counted_schema(model: type[Record], field: str, count: int) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema["properties"][field].update(minItems=count, maxItems=count)
    return schema


async def outline(
    model: Model,
    premise: str,
    count: int,
    scenes: int,
    words: int,
    length_unit: LengthUnit = "words",
) -> Outline:
    schema = counted_schema(Outline, "chapters", count)
    entity_budget = min(schema["properties"]["entities"]["maxItems"], 6 + count * scenes)
    schema["properties"]["entities"]["maxItems"] = entity_budget
    schema["properties"]["viewpoints"]["maxItems"] = entity_budget - 1
    schema["properties"]["chapters"]["items"] = {"$ref": "#/$defs/SceneChapter"}
    definitions = schema["$defs"]
    del definitions["Chapter"], definitions["Requirement"]
    chapter = definitions["SceneChapter"]
    chapter["properties"]["scenes"].update(minItems=scenes, maxItems=scenes)
    for field_name in ("required_phrases", "forbidden_phrases"):
        del chapter["properties"][field_name]
    del definitions["SceneBrief"]["properties"]["phrases_in_order"]
    prompt = templates.get_template("outline.j2").render(
        premise=premise,
        count=count,
        scenes=scenes,
        words=words,
        length_unit=length_unit,
        entity_budget=entity_budget,
    )
    result = await model.structured(prompt, Outline, schema)
    if len(result.chapters) != count:
        raise ValueError("Model did not deliver the requested chapter count")
    for item in result.chapters:
        if not isinstance(item, SceneChapter) or len(item.scenes) != scenes:
            raise ValueError("Plan the requested scenes in every chapter")
        if (
            item.required_phrases
            or item.forbidden_phrases
            or any(scene.phrases_in_order for scene in item.scenes)
        ):
            raise ValueError("Only the author can set exact phrase constraints")
    return result


@dataclass(frozen=True)
class Author:
    model: Model
    book: Book
    number: int
    history: list[Publication]
    ending: str
    passages: dict[int, str]
    continuity: list[Change] = field(default_factory=list)
    accepted_words: int = 0
    manuscript: str = ""

    def prompt(self, name: str, **values: object) -> str:
        return templates.get_template(name).render(
            book=self.book,
            number=self.number,
            history=self.history,
            ending=self.ending,
            passages=self.passages,
            continuity=self.continuity,
            accepted_words=self.accepted_words,
            manuscript=self.manuscript,
            chapter_plan=self.book.outline.chapters[self.number - 1],
            goals=self.book.outline.chapters[self.number - 1].goals(self.book.scenes_per_chapter),
            **values,
        )

    async def plan(self) -> ScenePlan:
        chapter = self.book.outline.chapters[self.number - 1]
        if isinstance(chapter, SceneChapter):
            return ScenePlan(scenes=list(chapter.scenes))
        schema = counted_schema(ScenePlan, "scenes", self.book.scenes_per_chapter)
        schema["properties"]["scenes"]["items"] = {"$ref": "#/$defs/Scene"}
        del schema["$defs"]["SceneBrief"]
        fields = schema["$defs"]["Scene"]["properties"]
        fields["viewpoint"] = {"type": "string", "enum": self.book.outline.viewpoints}
        fields["place"] = {"type": "string", "enum": self.book.outline.names("place")}
        plan = await self.model.structured(self.prompt("plan.j2"), ScenePlan, schema)
        plan.check(self.book, self.number)
        return plan

    async def draft(
        self, plan: ScenePlan, position: int, prior: list[str], original: str, issues: list[str]
    ) -> str:
        chapter = self.book.outline.chapters[self.number - 1]
        scene = plan.scenes[position - 1]
        context: dict[str, object] = {}
        if isinstance(scene, SceneBrief):
            catalog = self.book.outline
            names = set(catalog.mentions(f"{scene.start} {scene.action} {scene.turn}"))
            names.update((scene.viewpoint, scene.place))
            objects = names.intersection(catalog.names("object"))
            names.update(
                entry.name
                for entry in catalog.entities
                if entry.kind == "place"
                and objects.intersection(catalog.mentions(entry.description))
            )
            forbidden = [text.casefold() for text in chapter.forbidden_phrases]

            def allowed(text: str) -> bool:
                return not any(phrase in text.casefold() for phrase in forbidden)

            following = plan.scenes[position].action if position < len(plan.scenes) else ""
            if not allowed(following) or any(
                word in following for word in chapter.required_phrases
            ):
                following = ""
            context = {
                "cast": [
                    entry
                    for entry in catalog.entities
                    if entry.name in names and allowed(entry.name) and allowed(entry.description)
                ],
                "premise": self.book.premise if allowed(self.book.premise) else "",
                "setting": catalog.setting if allowed(catalog.setting) else "",
                "following": following,
                "missing_phrases": [
                    phrase
                    for phrase in unassigned_phrases(chapter)
                    if not any(phrase in text for text in prior)
                ],
            }
        return await self.model.prose(
            self.prompt(
                "scene.j2" if isinstance(scene, SceneBrief) else "draft.j2",
                scene=scene,
                **context,
                position=position,
                prior=prior[-1][-2000:] if prior else "",
                original=original,
                issues=issues,
                words=self.book.scene_words(
                    self.number,
                    position,
                    self.accepted_words + sum(self.book.measure(text) for text in prior),
                ),
            )
        )

    async def review(
        self, plan: ScenePlan, scenes: list[str], request: Finding | None = None
    ) -> Assessment:
        plan.check(self.book, self.number)
        if len(scenes) != len(plan.scenes):
            raise ValueError("Review needs a complete draft of every planned scene")
        chapter = self.book.outline.chapters[self.number - 1]
        planned = isinstance(chapter, SceneChapter)
        lines = [paragraphs(text) for text in scenes]
        schema = (
            counted_schema(Reading, "transitions", len(lines) - 1)
            if planned
            else counted_schema(Review, "events", len(lines))
        )
        schema["properties"]["issues"]["maxItems"] = 12
        finding = schema["$defs"]["Finding"]
        finding["required"].append("blocking")
        finding["properties"]["scene"]["maximum"] = len(lines)
        review: Assessment
        if planned:
            finding["required"].append("paragraph")
            finding["properties"] = {
                key: finding["properties"][key]
                for key in ("scene", "paragraph", "repair", "blocking")
            }
            items = []
            for scene in lines:
                number = {"type": "integer", "minimum": 0, "maximum": len(scene)}
                items.append(
                    {
                        "type": "object",
                        "properties": {"action": number, "end": number},
                        "required": ["action", "end"],
                        "additionalProperties": False,
                    }
                )
            del schema["$defs"]["SceneEvidence"]
            schema["properties"]["coverage"] = {
                "type": "array",
                "prefixItems": items,
                "minItems": len(lines),
                "maxItems": len(lines),
            }
            reading = await self.model.structured(
                self.prompt("assessment.j2", plan=plan, scenes=lines, request=request),
                Reading,
                schema,
            )
            if any("paragraph" not in issue.model_fields_set for issue in reading.issues):
                raise ValueError("Review must cite its findings")
            review = Assessment(
                coverage=[
                    paragraph for pair in reading.coverage for paragraph in (pair.action, pair.end)
                ],
                transitions=reading.transitions,
                issues=reading.issues,
            )
        else:
            goals = chapter.goals(len(lines))
            schema["required"].insert(0, "summary")
            schema["properties"]["summary"] = schema["properties"]["summary"]["anyOf"][0]
            schema["required"].append("coverage")
            schema["properties"]["coverage"] = {
                "type": "array",
                "prefixItems": [
                    {"type": "integer", "minimum": 0, "maximum": len(lines[goal.scene - 1])}
                    for goal in goals
                ],
                "minItems": len(goals),
                "maxItems": len(goals),
            }
            del schema["properties"]["transitions"], finding["properties"]["paragraph"]
            present = self.memory_schema(schema, plan, scenes, lines)
            review = await self.model.structured(
                self.prompt("review.j2", plan=plan, scenes=lines, present=present, request=request),
                Review,
                schema,
            )
            self.validate_facts(review, len(scenes))
        if any("blocking" not in issue.model_fields_set for issue in review.issues):
            raise ValueError("Review must classify every finding")
        if len(review.issues) > 12:
            raise ValueError("Review exceeded the allowed number of findings")
        if planned:
            voice = narration_findings(self.book.outline.style, lines)
            if voice:
                review = review.model_copy(update={"issues": [*review.issues, *voice]})
        return review.checked(self.book, self.number, plan, scenes)

    async def record(self, plan: ScenePlan, scenes: list[str], assessment: Assessment) -> Review:
        if isinstance(assessment, Review):
            return assessment
        account = await self.account(plan, scenes)
        result = Review(
            **account.model_dump(exclude_unset=True), **assessment.model_dump(exclude_unset=True)
        )
        return result.checked(self.book, self.number, plan, scenes)

    async def account(self, plan: ScenePlan, scenes: list[str]) -> Account:
        schema = counted_schema(Account, "events", len(scenes))
        lines = [paragraphs(text) for text in scenes]
        present = self.memory_schema(schema, plan, scenes, lines)
        prompt = templates.get_template("account.j2").render(
            scenes=lines, present=present, viewpoints=[scene.viewpoint for scene in plan.scenes]
        )
        account = await self.model.structured(prompt, Account, schema)
        self.validate_facts(account, len(scenes))
        return account

    @staticmethod
    def validate_facts(account: Account, count: int) -> None:
        if any("kind" not in fact.model_fields_set for fact in account.facts):
            raise ValueError("Review must classify every fact")
        if len(account.facts) > 4 * count:
            raise ValueError("Review exceeded the allowed number of facts")

    def memory_schema(
        self, schema: dict[str, Any], plan: ScenePlan, scenes: list[str], lines: list[list[str]]
    ) -> list[list[str]]:
        catalog = self.book.outline
        present = [catalog.mentions(text) for text in scenes]
        template = schema["$defs"]["Fact"]
        template["required"].extend(["kind", "paragraph"])
        if schema["title"] == "Account":
            template["properties"] = {
                key: template["properties"][key]
                for key in ("scene", "kind", "subject", "target", "paragraph", "detail")
            }
        choices = []
        for position, scene in enumerate(plan.scenes, 1):
            names = present[position - 1]
            if scene.viewpoint not in names:
                names.append(scene.viewpoint)
            choices.append(
                {
                    **template,
                    "properties": {
                        **template["properties"],
                        "scene": {"const": position},
                        "subject": {
                            "type": "string",
                            "enum": [name for name in names if name in catalog.names("character")],
                        },
                        "target": {"type": "string", "enum": names},
                        "paragraph": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": len(lines[position - 1]),
                        },
                    },
                }
            )
        schema["properties"]["facts"]["maxItems"] = 4 * len(scenes)
        schema["$defs"]["Fact"] = {"anyOf": choices}
        return present
