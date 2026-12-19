import json

import httpx

from saga.config.settings import Settings
from saga.content import ContentManager
from saga.draft import Action, Replacement
from saga.library import open_library
from saga.model import Model
from saga.story import Fact, Finding, Publication, Record, Reference, Review, Scene, ScenePlan
from saga.workflow import Writer

PLAN = ScenePlan(
    scenes=[
        Scene(viewpoint="Ada", place="Pier", action="Arrive", turn="Ask"),
        Scene(viewpoint="Ben", place="Pier", action="Wait", turn="Pay"),
    ]
)
FIRST = "Ben holds out a coin to Ada."
SECOND = "“Keep it,” I say.  \r\n\r\nThe sail fills."
REVIEW = Review(
    summary="Ben kept his coin.",
    events=["Ben offered money.", "Ada declined."],
    facts=[
        Fact(
            scene=1,
            subject="Ben",
            target="Ada",
            detail="Ben offered the fare.",
            kind="relationship",
            paragraph=1,
        )
    ],
    issues=[],
    coverage=[1],
)
FINDINGS = REVIEW.model_copy(
    update={"issues": [Finding(scene=1, repair="Keep the viewpoint consistent.")]}
)


class StoryGraph:
    def __init__(self) -> None:
        self.chapters: list[Publication] = []
        self.fail = ""
        self.requests: list[tuple[int, list[str], list[float]]] = []

    async def open(self, accepted: list[str], pending: str | None) -> None:
        existing = [chapter.digest for chapter in self.chapters]
        assert existing == accepted or existing == [*accepted, pending]

    async def recall(
        self, before: int, names: list[str], embedding: list[float], limit: int
    ) -> list[Reference]:
        self.requests.append((before, names, embedding))
        return [
            Reference(number=i, scene=1, similarity=0.8 if embedding else None)
            for i in range(before - 1, max(0, before - limit - 1), -1)
        ]

    async def publish(self, chapter: Publication) -> None:
        if self.fail == "before":
            raise ConnectionError("before")
        if chapter.number == len(self.chapters) + 1:
            self.chapters.append(chapter)
        assert self.chapters[-1] == chapter
        if self.fail == "after":
            raise ConnectionError("after")


class Responses:
    def __init__(self, *responses: str | Record | int) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.embedded: list[str] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            self.embedded.extend(body["input"])
            vectors = [[0.1, 0.2] if "lantern" in text else [0.2, -0.1] for text in body["input"]]
            return httpx.Response(200, json={"embeddings": vectors})
        if request.url.path == "/api/embeddings":
            self.embedded.append(body["prompt"])
            return httpx.Response(200, json={"embedding": [0.1, 0.2]})
        assert request.url.path == "/v1/chat/completions"
        self.prompts.append(body["messages"][1]["content"])
        output = self.responses.pop(0)
        if isinstance(output, int):
            return httpx.Response(output)
        if isinstance(output, Record):
            assert body["response_format"]["json_schema"]["name"] == type(output).__name__
            output = output.model_dump_json()
        else:
            assert "response_format" not in body
        message = {"role": "assistant", "content": output}
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": message}]}
        )

    async def write(
        self,
        files: ContentManager,
        graph: StoryGraph,
        limit: int = 1,
        *,
        command: Action = "generate",
        note: Finding | Replacement | None = None,
    ) -> None:
        with files.lock(), open_library(files, writable=True) as library:
            dimensions = library.project.dimensions
            settings = Settings(
                model="writer",
                dimensions=dimensions,
                embedding_url="http://localhost:11434" if dimensions else None,
                embedding_model="example" if dimensions else None,
            )
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.respond)) as client:
                writer = Writer(library, Model(settings, client), graph, print)
                await writer.generate(limit, command=command, note=note)
        assert not self.responses
