from pathlib import Path

import httpx
import pytest

from saga.config.settings import Settings
from saga.content import ContentManager, decode
from saga.library import approve
from saga.model import Model
from saga.story import Book, Project, Proposal

from .examples import Responses


async def test_proposal_and_edit_are_shared_and_require_the_displayed_plan(
    tmp_path: Path, planned_book: Book
) -> None:
    from saga.service import BookRequest, propose, save_plan

    files = ContentManager(tmp_path / "ferry")
    request = BookRequest(premise=planned_book.premise, chapters=2, scenes=2, words=403)
    provider = Responses(planned_book.outline)
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider.respond)) as client:
        draft = await propose(files, request, Model(Settings(model="demo"), client))
    assert draft.model_dump() == planned_book.model_dump()
    candidate = draft.model_copy(deep=True)
    candidate.outline.chapters[0] = planned_book.outline.chapters[0].model_copy(
        update={"title": "New title"}
    )
    save_plan(files, draft, candidate)
    assert decode(Book, files.read("book.json")).outline.chapters[0].title == "New title"
    with pytest.raises(ValueError, match="changed"):
        save_plan(files, draft, draft)
    assert decode(Proposal, files.read("book.json")) == candidate
    assert not files.path("saga.sqlite").exists()


def test_approved_plans_cannot_be_edited(project: Project, tmp_path: Path) -> None:
    from saga.service import save_plan

    files = ContentManager(tmp_path / "sealed")
    files.create()
    files.write("book.json", project.book.encode())
    with files.lock():
        approve(files, project)
    draft = decode(Proposal, files.read("book.json"))
    with pytest.raises(ValueError, match="approved"):
        save_plan(files, draft, draft.model_copy(update={"target_words": 600}))
    assert files.read("book.json") == project.book.encode()


def test_desktop_service_values_are_independent_of_shell_and_dotenv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saga.config.settings import Services

    monkeypatch.setenv("SAGA_API_KEY", "shell")
    Path("saga.env").write_text("SAGA_TEXT_URL=http://wrong.invalid/v1")
    assert Settings(model="story").api_key.get_secret_value() == "shell"
    manual = Services(model="story")
    assert manual.text_url == "http://127.0.0.1:8080/v1" and not manual.api_key
    assert manual.binding == Settings(model="story", text_url=manual.text_url).binding
