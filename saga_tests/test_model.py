import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from saga.author import Author, outline
from saga.config.settings import Settings
from saga.content import decode
from saga.model import Model
from saga.story import Book, Chapter, Finding, Requirement, Review, Scene, ScenePlan

from .examples import FIRST, PLAN, REVIEW, SECOND, Responses


def test_settings_are_local_explicit_and_credential_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Path(".env").write_text("SAGA_MODEL=unrelated\n")
    with pytest.raises(ValidationError):
        Settings()
    Path("saga.env").write_text("SAGA_MODEL=local\nSAGA_API_KEY=private-token\n")
    original = Settings()
    assert original.model == "local" and "private-token" not in str(original)
    monkeypatch.setenv("SAGA_API_KEY", "rotated")
    assert Settings().binding == original.binding
    monkeypatch.setenv("SAGA_MODEL", "new-model")
    assert Settings().binding != original.binding and original.model == "local"


def test_invalid_service_values_do_not_disclose_inputs() -> None:
    with pytest.raises(ValidationError) as error:
        Settings(model="demo", text_url="http://writer:private-token@host/v1")
    assert "private-token" not in str(error.value)
    with pytest.raises(ValidationError, match="together"):
        Settings(model="demo", dimensions=3)
    with pytest.raises(ValidationError, match="Bolt"):
        Settings(model="demo", neo4j_uri="http://localhost")


async def test_temperature_is_selected_per_writing_task(book: Book) -> None:
    default = Settings(model="writer")
    assert (
        default.planning_temperature,
        default.prose_temperature,
        default.review_temperature,
    ) == (
        0.3,
        0.8,
        0.3,
    )
    Path("saga.env").write_text(
        "SAGA_PLANNING_TEMPERATURE=0.1\nSAGA_PROSE_TEMPERATURE=0.6\nSAGA_REVIEW_TEMPERATURE=0\n"
    )
    settings = Settings(model="writer")
    assert settings.binding == default.binding
    responses = Responses(PLAN, FIRST, REVIEW)
    sent: list[float] = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["temperature"])
        return responses.respond(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        author = Author(Model(settings, client), book, 1, [], "", {})
        plan = await author.plan()
        scene = await author.draft(plan, 1, [], "", [])
        assert await author.review(plan, [scene, SECOND]) == REVIEW
    assert sent == [0.1, 0.6, 0.0]


def test_temperature_must_be_nonnegative_and_finite() -> None:
    for field, invalid in [("PLANNING", "-0.5"), ("PROSE", "nan"), ("REVIEW", "inf")]:
        Path("saga.env").write_text(f"SAGA_{field}_TEMPERATURE={invalid}\n")
        with pytest.raises(ValidationError, match=f"{field.lower()}_temperature"):
            Settings(model="writer")


def test_json_and_book_contracts(book: Book) -> None:
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        decode(Review, '{"facts":[{"scene":1,"scene":2}]}')
    with pytest.raises(ValueError, match="valid JSON number"):
        decode(Review, '{"facts":[{"scene":NaN}]}')
    with pytest.raises(ValidationError):
        Book.model_validate({**book.model_dump(), "target_words": "400"})
    with pytest.raises(ValidationError):
        Book.model_validate({**book.model_dump(), "target_words": True})
    with pytest.raises(ValidationError):
        Book.model_validate({**book.model_dump(), "extras": {}})
    with pytest.raises(ValidationError, match="distinct name"):
        decode(Book, book.model_dump_json().replace('"Ben"', '"ADA"'))
    assert [book.scene_words(c, s) for c in (1, 2) for s in (1, 2)] == [101, 101, 101, 100]


def test_plan_uses_the_approved_catalog_and_count(book: Book) -> None:
    scene = Scene(viewpoint="Ada", place="Pier", action="Row", turn="Ground")
    with pytest.raises(ValueError, match="number"):
        ScenePlan(scenes=[scene]).check(book)
    with pytest.raises(ValueError, match="Viewpoint"):
        ScenePlan(scenes=[scene, scene.model_copy(update={"viewpoint": "Pier"})]).check(book)
    with pytest.raises(ValueError, match="location"):
        ScenePlan(scenes=[scene, scene.model_copy(update={"place": "Forest"})]).check(book)


def test_only_approved_characters_can_hold_a_viewpoint(book: Book) -> None:
    plan = book.model_dump()
    plan["outline"]["viewpoints"] = ["Ada"]
    selected = Book.model_validate(plan)
    assert selected.outline.names("character") == ["Ada", "Ben"]
    scene = Scene(viewpoint="Ben", place="Pier", action="Row", turn="Ground")
    with pytest.raises(ValueError, match="approved narrators"):
        ScenePlan(scenes=[scene, scene]).check(selected)
    for names in (["Ada", "Ada"], ["Pier"], ["Unknown"]):
        plan["outline"]["viewpoints"] = names
        with pytest.raises(ValidationError, match="viewpoint once"):
            Book.model_validate(plan)


async def test_outline_request_uses_schema_budget_and_original_premise(planned_book: Book) -> None:
    book = planned_book
    settings = Settings(model="writer", api_key=SecretStr("testing"), max_tokens=600)

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer testing"
        payload = json.loads(request.content)
        assert payload["model"] == "writer" and payload["max_tokens"] == 600
        schema = payload["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["chapters"]["minItems"] == 2
        assert schema["properties"]["chapters"]["maxItems"] == 2
        assert schema["properties"]["entities"]["maxItems"] == 10
        chapters = schema["properties"]["chapters"]["items"]
        chapter = schema["$defs"][chapters["$ref"].split("/")[-1]]
        assert set(chapter["properties"]) == {"title", "scenes"}
        scenes = chapter["properties"]["scenes"]
        assert scenes["minItems"] == scenes["maxItems"] == 2
        fields = schema["$defs"][scenes["items"]["$ref"].split("/")[-1]]
        assert (
            set(fields["required"])
            == set(fields["properties"])
            == {"viewpoint", "place", "start", "action", "turn"}
        )
        assert list(fields["properties"]) == ["viewpoint", "place", "start", "action", "turn"]
        assert book.premise in payload["messages"][1]["content"]
        message = {"role": "assistant", "content": book.outline.model_dump_json()}
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": message}],
                "timings": {"cache_n": 3},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        result = await outline(Model(settings, client), book.premise, 2, 2, 403)
        assert result == book.outline


async def test_review_offers_only_cited_names_and_the_scene_viewpoint(book: Book) -> None:
    review = Review(
        summary="Crossing.", events=["A search.", "A meeting."], facts=[], issues=[], coverage=[1]
    )

    def reply(request: httpx.Request) -> httpx.Response:
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        pairs = [item["properties"] for item in schema["$defs"]["Fact"]["anyOf"]]
        assert [
            (item["scene"]["const"], item["subject"]["enum"], item["target"]["enum"])
            for item in pairs
        ] == [(1, ["Ada"], ["Ada"]), (2, ["Ada", "Ben"], ["Ada", "Ben", "Pier"])]
        assert schema["$defs"]["Finding"]["properties"]["scene"]["maximum"] == 2
        message = {"role": "assistant", "content": review.model_dump_json()}
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": message}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        author = Author(Model(Settings(model="writer"), client), book, 1, [], "", {})
        assert (
            await author.review(PLAN, ["Ada looks for Benny.", "Ben meets Ada at the Pier."])
            == review
        )
    invalid = review.model_copy(update={"issues": [Finding(scene=3, repair="Fix timing.")]})
    with pytest.raises(ValueError, match="missing scene"):
        invalid.check(book, [["Ada"], ["Ada", "Ben", "Pier"]])


async def test_review_constrains_each_outcome_to_its_scene_paragraphs(book: Book) -> None:
    chapter = book.outline.chapters[0]
    assert isinstance(chapter, Chapter)
    chapter.requirements.extend(
        [
            Requirement(scene=1, outcome="Arrive."),
            Requirement(scene=2, outcome="Wait."),
            Requirement(scene=2, outcome="Pay."),
        ]
    )
    review = Review(
        summary="Arrival.", events=["Arrives.", "Pays."], facts=[], issues=[], coverage=[1, 1, 2]
    )

    def reply(request: httpx.Request) -> httpx.Response:
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["coverage"] == {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "prefixItems": [
                {"type": "integer", "minimum": 0, "maximum": count} for count in (1, 2, 2)
            ],
        }
        message = {"role": "assistant", "content": review.model_dump_json()}
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": message}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        author = Author(Model(Settings(model="writer"), client), book, 1, [], "", {})
        assert await author.review(PLAN, ["Ada arrives.", "Ben waits.\n\nHe pays."]) == review


@pytest.mark.parametrize(
    ("finish", "content", "refusal"),
    [
        ("length", "cut off", None),
        ("stop", "", None),
        ("stop", " \t", None),
        ("stop", "secret body", "no"),
        ("stop", "<think>notes</think>", None),
        ("stop", "# Chapter 1\nA draft.", None),
        ("stop", ["parts"], None),
    ],
)
async def test_rejected_completion(finish: str, content: object, refusal: str | None) -> None:
    message = {"role": "assistant", "content": content, "refusal": refusal}
    response = {"choices": [{"finish_reason": finish, "message": message}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(ValueError) as error:
            await Model(Settings(model="writer"), client).prose("private premise")
    assert "secret body" not in str(error.value) and "private premise" not in str(error.value)
    if finish == "length":
        assert "SAGA_MAX_TOKENS" in str(error.value)


@pytest.mark.parametrize("vector", [[1], [0, 0], [True, 1], ["0", "1"], [1, float("nan")]])
async def test_rejected_embedding(vector: list[object]) -> None:
    settings = Settings(
        model="writer",
        embedding_url="http://localhost:11434",
        embedding_model="vector",
        dimensions=2,
    )
    data = json.dumps({"embedding": vector}).encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=data))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(ValueError):
            await Model(settings, client).embed("summary")


@pytest.mark.parametrize("use_example", [False, True])
async def test_default_chat_allows_silent_reasoning_and_returns_only_prose(
    use_example: bool,
) -> None:
    if use_example:
        example = Path(__file__).parents[1] / "saga.env.example"
        Path("saga.env").write_bytes(example.read_bytes())
    settings = Settings(model="writer")

    async def reply(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["max_tokens"] == 65_536
        limits = request.extensions["timeout"]
        assert limits["read"] is None
        assert all(0 < limits[phase] <= 30 for phase in ("connect", "write", "pool"))
        await asyncio.sleep(0)
        message = {"role": "assistant", "reasoning_content": "Private notes.", "content": FIRST}
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": message}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        assert await Model(settings, client).prose("hello") == FIRST
    assert settings.timeout_seconds == 0


def test_timeout_allows_zero_but_rejects_negative_and_nonfinite_values() -> None:
    Path("saga.env").write_text("SAGA_TIMEOUT_SECONDS=0\n")
    settings = Settings(model="writer")
    assert settings.timeout_seconds == 0
    assert (
        settings.binding == Settings(model="writer", timeout_seconds=300, max_tokens=8192).binding
    )
    for invalid in ("-1", "nan", "inf"):
        Path("saga.env").write_text(f"SAGA_TIMEOUT_SECONDS={invalid}\n")
        with pytest.raises(ValidationError, match="timeout_seconds"):
            Settings(model="writer")


async def test_request_size_and_time_limits() -> None:
    calls = []

    async def stall(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(stall)) as client:
        with pytest.raises(ValueError, match="MAX_REQUEST_BYTES"):
            await Model(Settings(model="demo", max_request_bytes=10), client).prose("hello")
        assert len(calls) == 0
        with pytest.raises(TimeoutError):
            await Model(Settings(model="demo", timeout_seconds=0.05), client).prose("hello")
        assert len(calls) == 1


def test_remaining_word_target_preserves_room_for_the_ending(book: Book) -> None:
    assert book.scene_words(1, 1, 0) == 101
    assert book.scene_words(1, 2, 124) == 93
    assert book.scene_words(2, 1, 900) == 76
    assert book.scene_words(2, 2, 0) == 125
    assert book.scene_words(2, 2, 303) == 100


async def test_approved_scenes_are_drafted_directly_without_replanning(planned_book: Book) -> None:
    replies = Responses(FIRST, SECOND)
    async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
        author = Author(Model(Settings(model="writer"), client), planned_book, 1, [], "", {})
        plan = await author.plan()
        assert replies.prompts == []
        assert await author.draft(plan, 1, [], "", []) == FIRST
        assert await author.draft(plan, 2, [FIRST], "", []) == SECOND
    first, second = replies.prompts
    assert "The tide is rising." in first and first.count("Ben offers Ada a coin.") == 1
    assert "Ada points to the boat." in first and "The sail fills." not in first
    assert "Ada refuses the fare." in first and "next scene" in first
    assert "Ben still holds the coin." in second and second.count("Ada refuses the fare.") == 1
    assert "The sail fills." in second and "Ben offers Ada a coin." not in second
    assert "Ben steps ashore." not in first + second


def test_single_scene_plan_is_the_chapter_authority(book: Book) -> None:
    data = book.model_dump()
    data["outline"]["chapters"] = [
        {
            "title": "Boarding",
            "scenes": [{**s.model_dump(), "start": "The boat waits."} for s in PLAN.scenes],
        }
    ]
    approved = Book.model_validate(data)
    assert [goal.outcome for goal in approved.outline.chapters[0].goals(2)] == [
        "Arrive",
        "Ask",
        "Wait",
        "Pay",
    ]


def test_approval_rejects_incomplete_and_competing_plans(planned_book: Book) -> None:
    data = planned_book.model_dump()
    chapter = data["outline"]["chapters"][0]
    for extra in [{"beat": "Something else."}, {"requirements": []}]:
        changed = planned_book.model_dump()
        changed["outline"]["chapters"][0].update(extra)
        with pytest.raises(ValidationError):
            Book.model_validate(changed)
    for field, value in [("place", "Moon"), ("viewpoint", "Pier"), ("start", None)]:
        changed = planned_book.model_dump()
        changed["outline"]["chapters"][0]["scenes"][0][field] = value
        with pytest.raises(ValidationError):
            Book.model_validate(changed)
    chapter["scenes"].pop()
    with pytest.raises(ValidationError):
        Book.model_validate(data)


async def test_review_and_memory_have_disjoint_inputs_and_outputs(planned_book: Book) -> None:
    from saga.story import Account, Reading, SceneEvidence

    replies = Responses(
        Reading(
            coverage=[SceneEvidence(action=1, end=0), SceneEvidence(action=1, end=2)],
            transitions=[True],
            issues=[],
        ),
        Account(events=["An offer.", "Refusal."], facts=[]),
    )
    schemas = []
    temperatures = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        schemas.append(body["response_format"]["json_schema"]["schema"])
        temperatures.append(body["temperature"])
        return replies.respond(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        model = Model(Settings(model="writer", review_temperature=0.0), client)
        author = Author(model, planned_book, 1, [], "Unrelated history.", {})
        plan = await author.plan()
        assessment = await author.review(plan, [FIRST, SECOND])
        assert assessment.issues == [
            Finding(scene=1, repair="Ada points to the boat.", blocking=True)
        ]
        assert assessment.blocked(planned_book)
        review = await author.record(plan, [FIRST, SECOND], assessment)
    assert review.issues == assessment.issues
    assert review.events == ["An offer.", "Refusal."]
    assert review.recap == "An offer. Refusal."
    assert b'"summary"' not in review.encode()
    assert review.checked(planned_book, 1, plan, [FIRST, SECOND]) == review
    review_prompt, account_prompt = replies.prompts
    assert temperatures == [0, 0]
    assert "Ada points to the boat." in review_prompt and "[1] " + FIRST in review_prompt
    assert review_prompt.count(planned_book.premise) == 1
    assert review_prompt.index(planned_book.premise) < review_prompt.index(FIRST)
    assert "summary" not in account_prompt
    assert "[1] " + FIRST in account_prompt and "[2] The sail fills." in account_prompt
    for text in (
        planned_book.premise,
        "Ada points to the boat.",
        "Unrelated history.",
        "Ben steps ashore.",
    ):
        assert text not in account_prompt
    judge, memory = schemas
    assert (
        set(judge["required"]) == set(judge["properties"]) == {"coverage", "transitions", "issues"}
    )
    evidence = judge["properties"]["coverage"]["prefixItems"]
    assert [item["properties"]["action"]["maximum"] for item in evidence] == [1, 2]
    assert [item["properties"]["end"]["maximum"] for item in evidence] == [1, 2]
    assert (
        review_prompt.index("Ada points to the boat.")
        < review_prompt.index(FIRST)
        < review_prompt.index("Ada refuses the fare.")
    )
    assert (
        judge["properties"]["transitions"]["minItems"]
        == judge["properties"]["transitions"]["maxItems"]
        == 1
    )
    assert list(judge["$defs"]["Finding"]["properties"]) == [
        "scene",
        "paragraph",
        "repair",
        "blocking",
    ]
    assert set(judge["$defs"]["Finding"]["required"]) == {
        "scene",
        "paragraph",
        "repair",
        "blocking",
    }
    assert set(memory["required"]) == set(memory["properties"]) == {"events", "facts"}
    assert "Fact" not in judge["$defs"] and "Finding" not in memory["$defs"]
    assert list(memory["$defs"]["Fact"]["anyOf"][0]["properties"]) == [
        "scene",
        "kind",
        "subject",
        "target",
        "paragraph",
        "detail",
    ]


async def test_new_review_validates_citations_and_all_boundaries(planned_book: Book) -> None:
    from saga.story import Assessment

    async with httpx.AsyncClient() as client:
        plan = await Author(
            Model(Settings(model="writer"), client), planned_book, 1, [], "", {}
        ).plan()
    assessment = Assessment(issues=[], coverage=[1, 1, 1, 2], transitions=[False])
    checked = assessment.checked(planned_book, 1, plan, [FIRST, SECOND])
    assert checked.blocked(planned_book)
    assert len(checked.issues) == 1 and checked.issues[0].scene == 2
    assert "scene 1" in checked.issues[0].repair
    assert checked.checked(planned_book, 1, plan, [FIRST, SECOND]) == checked
    examples: list[tuple[dict[str, object], str]] = [
        ({"transitions": []}, "transition"),
        ({"transitions": [True, False]}, "transition"),
        ({"coverage": [1, 2, 1, 2]}, "paragraph"),
        ({"issues": [Finding(scene=1, paragraph=2, repair="Fix.")]}, "paragraph"),
        ({"issues": [Finding(scene=3, repair="Fix.")]}, "missing scene"),
    ]
    for update, reason in examples:
        with pytest.raises(ValueError, match=reason):
            assessment.model_copy(update=update).checked(planned_book, 1, plan, [FIRST, SECOND])
    with pytest.raises(ValueError, match="approved scenes"):
        assessment.checked(planned_book, 1, PLAN, [FIRST, SECOND])


def test_legacy_review_roundtrips_without_checksum_drift() -> None:
    data = b'{"summary":"Port.","events":["Port."],"facts":[],"issues":[{"scene":1,"repair":"Clarify."}],"coverage":[1]}'
    assert decode(Review, data).encode() == data


@pytest.mark.parametrize(
    "vectors", [[[1.0, 0.0]], [[1.0], [0.0]], [[1.0, 0.0], [0.0, 0.0]], [[True, 0.0], [1.0, 0.0]]]
)
async def test_paragraph_embeddings_check_batch_size_and_each_vector(vectors: object) -> None:
    settings = Settings(
        model="writer", embedding_url="http://localhost:11434", embedding_model="test", dimensions=2
    )

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        assert json.loads(request.content) == {
            "model": "test",
            "input": ["a", "b"],
            "truncate": False,
        }
        return httpx.Response(200, json={"embeddings": vectors})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(ValueError):
            await Model(settings, client).embed_passages(["a", "b"])


@pytest.mark.parametrize(
    ("url", "openai"),
    [
        ("http://localhost:11434", False),
        ("http://localhost:8000/v1", True),
        ("http://localhost:8000/v1/", True),
        ("https://example.test/api/v1", True),
        ("http://localhost:8000/v10", False),
    ],
)
def test_embedding_protocol_follows_the_address(url: str, openai: bool) -> None:
    settings = Settings(model="writer", embedding_url=url, embedding_model="test", dimensions=2)
    assert settings.openai_embeddings is openai


async def test_openai_embeddings_keep_input_order_and_send_the_key() -> None:
    settings = Settings(
        model="writer",
        embedding_url="http://localhost:8000/v1",
        embedding_model="test",
        embedding_key=SecretStr("memory"),
        dimensions=2,
    )
    seen: list[object] = []

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer memory"
        body = json.loads(request.content)
        seen.append(body)
        data = [
            {"object": "embedding", "index": i, "embedding": [float(i + 1), 1.0]}
            for i in range(len(body["input"]))
        ]
        return httpx.Response(200, json={"object": "list", "data": data[::-1], "usage": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        model = Model(settings, client)
        assert await model.embed("one") == [1.0, 1.0]
        texts = [f"p{n}" for n in range(33)]
        vectors = await model.embed_passages(texts)
    assert seen[0] == {"model": "test", "input": ["one"]}
    assert [len(item["input"]) for item in seen[1:]] == [32, 1]  # type: ignore[index]
    assert vectors[:2] == [[1.0, 1.0], [2.0, 1.0]] and vectors[32] == [1.0, 1.0]


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "embedding": [1.0, 0.0]}],
        [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}],
        [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 2, "embedding": [0.0, 1.0]}],
        [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 1, "embedding": [1.0]}],
        [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 1, "embedding": [0.0, 0.0]}],
        [{"embedding": [1.0, 0.0]}, {"embedding": [0.0, 1.0]}],
    ],
)
async def test_openai_embeddings_check_indices_and_each_vector(data: object) -> None:
    settings = Settings(
        model="writer",
        embedding_url="http://localhost:8000/v1",
        embedding_model="test",
        dimensions=2,
    )

    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": data})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(ValueError):
            await Model(settings, client).embed_passages(["a", "b"])


async def test_scene_prompt_limits_background_to_the_current_cast_and_allowed_facts() -> None:
    from .evaluate import STORIES

    book = decode(Book, (STORIES / "bell.json").read_bytes())
    replies = Responses(FIRST, SECOND)
    async with httpx.AsyncClient(transport=httpx.MockTransport(replies.respond)) as client:
        author = Author(Model(Settings(model="writer"), client), book, 1, [], "", {})
        plan = await author.plan()
        await author.draft(plan, 1, [], "", [])
        await author.draft(plan, 2, [FIRST], "", [])
    for prompt in replies.prompts:
        assert "apprentice" not in prompt.lower()
        assert prompt.count("Oren") == 1
        assert prompt.count("floorboard") == 1
        assert book.outline.style in prompt
        assert "bandaged" in prompt
        assert "A heavy fog bell hangs here." in prompt
    assert "LOOK BELOW" not in replies.prompts[0] and "LOOK BELOW" in replies.prompts[1]


def test_a_legacy_plan_cannot_select_the_new_writer(book: Book, planned_book: Book) -> None:
    from saga.story import SceneChapter

    approved = planned_book.outline.chapters[0]
    assert isinstance(approved, SceneChapter)
    planned = ScenePlan(scenes=list(approved.scenes))
    with pytest.raises(ValueError, match="chapter format"):
        planned.check(book, 1)
    forged = ScenePlan(scenes=[*approved.scenes[:1], PLAN.scenes[1]])
    with pytest.raises(ValueError, match="approved scenes"):
        forged.check(planned_book, 1)
