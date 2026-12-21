import sys
from io import StringIO
from pathlib import Path

import httpx
import pytest

from saga.__main__ import arguments
from saga.assistant import Answer, ProposalReply, Suggestion, ask, revised
from saga.cli import chat
from saga.config.settings import Services
from saga.content import ContentManager
from saga.history import editable
from saga.model import Model
from saga.story import Book, Project

from .conftest import create_book
from .examples import FIRST, PLAN, REVIEW, SECOND, Responses, StoryGraph


async def test_proposals_are_scoped_and_validate_selected_edits(planned_book: Book) -> None:
    form = planned_book.model_dump()
    title = Suggestion(field="outline.title", value="Two banks")
    speaker = Suggestion(field="outline.chapters.0.scenes.0.viewpoint", value="Raven")
    proposal = ProposalReply(answer="A different viewpoint.", edits=[title, speaker])
    provider = Responses(proposal, proposal, proposal.model_copy(update={"edits": [title, title]}))
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider.respond)) as client:
        model = Model(Services(model="writer"), client)
        reply = await ask(model, "Change narration", [], form)
        assert revised(form, reply.changes[:1])["outline"]["title"] == "Two banks"
        assert form == planned_book.model_dump()
        with pytest.raises(ValueError, match="approved viewpoint"):
            revised(form, reply.changes)
        with pytest.raises(ValueError, match="unavailable"):
            await ask(model, "Change the opening", [reply.exchange], form, opening=1)
        with pytest.raises(ValueError, match="duplicate"):
            await ask(model, "Retry", [], form)
    assert "Change narration" in provider.prompts[1]


async def test_approved_chat_ranks_accepted_prose_and_excludes_the_held_draft(
    tmp_path: Path, project: Project
) -> None:
    settings = Services(
        model="writer",
        embedding_model="example",
        embedding_url="http://localhost:11434",
        dimensions=2,
    )
    files = create_book(
        tmp_path, project.model_copy(update={"dimensions": 2, "services": settings.binding})
    )
    graph = StoryGraph()
    scene = FIRST + " He lights the lantern."
    await Responses(PLAN, scene, SECOND, REVIEW).write(files, graph)
    await Responses(PLAN, "PRIVATE held draft about Ada and Ben.", "Dawn.", REVIEW).write(
        files, graph, command="preview"
    )
    provider = Responses(Answer(answer="The coin."), Answer(answer="An offer."))
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider.respond)) as client:
        model = Model(settings, client)
        question = "What was offered?"
        reply = await ask(model, question, [], {}, files=files)
        assert reply.sources[0].text == scene
        assert not reply.changes and "Chapter 1, scene 1, paragraph 1" in provider.prompts[0]
        assert FIRST in provider.prompts[0] and "PRIVATE" not in provider.prompts[0]
        assert provider.embedded[0] == question and scene in provider.embedded
        provider.embedded.clear()
        exact = await ask(model, "coin", [], {}, files=files)
        assert len(exact.sources) == 1 and not provider.embedded
        with pytest.raises(ValueError, match="approved connections"):
            await ask(Model(Services(model="other"), client), "coin", [], {}, files=files)
    assert len(provider.prompts) == 2


async def test_chat_cli_applies_only_explicit_selections(
    planned_book: Book, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = ContentManager(tmp_path)
    files.write("book.json", planned_book.encode())
    monkeypatch.setattr(sys, "argv", ["saga", "chat", "-p", "."])
    monkeypatch.setattr(sys, "stdin", StringIO("Suggest edits\n1\n\n"))
    provider = Responses(
        ProposalReply(
            answer="Two ideas",
            edits=[
                Suggestion(field="outline.title", value="Crossing"),
                Suggestion(field="premise", value="A different tale."),
            ],
        )
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider.respond)) as client:
        await chat(arguments(), Model(Services(model="writer"), client))
    assert editable(files).outline.title == "Crossing"
    assert editable(files).premise == planned_book.premise
