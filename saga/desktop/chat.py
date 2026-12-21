"""A conversation belongs to exactly one open form or approved book."""

from copy import deepcopy

import httpx
from PySide6.QtWidgets import QPlainTextEdit, QWidget

from ..assistant import Exchange, Response, ask, citation, revised
from ..config.settings import Services
from ..content import ContentManager
from ..editing import Form
from ..model import Model
from .jobs import Activity, Progress
from .tools import Edits, Floating, review
from .widgets import area, button, label, problem, row


class Chat(Floating):
    def __init__(
        self,
        parent: QWidget,
        settings: Services,
        edits: Edits | None = None,
        *,
        opening: int = 0,
        files: ContentManager | None = None,
    ) -> None:
        super().__init__(parent, "Ask about this book" if files else "Brainstorm")
        self.resize(396, 515)
        self.settings = settings
        self.files = files
        self.opening = opening
        self.edits = edits
        self.conversation: list[Exchange] = []
        self.pending: Response | None = None
        self.original: Form = {}
        self.activity = Activity(self)
        self.activity.changed.connect(self.busy)
        self.activity.failed.connect(self.failed)
        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText(
            "Ask about accepted chapters. Sources appear with the reply."
            if files
            else "Explore an idea, or ask for specific edits. You choose what to apply."
        )
        self.body.addWidget(label(settings.model, "muted"))
        self.body.addWidget(self.transcript, 1)
        self.status = label("", "muted")
        self.body.addWidget(self.status)
        self.question = area(80, "What would you like to explore?")
        self.body.addWidget(self.question)
        self.preview = button("Review edits", self.apply)
        self.preview.hide()
        self.send = button("Send", self.submit, "primary")
        self.stop = button("Stop", self.activity.cancel)
        self.stop.hide()
        self.body.addLayout(row(self.preview, None, self.stop, self.send))

    def busy(self, working: bool) -> None:
        self.question.setDisabled(working)
        self.send.setVisible(not working)
        self.stop.setVisible(working)
        self.status.setText("Thinking…" if working else "")

    def failed(self, message: str) -> None:
        self.status.setText("Stopped." if message.startswith("Stopped.") else message)

    def submit(self) -> None:
        question = self.question.toPlainText().strip()
        if not question or self.activity.busy:
            return
        self.preview.hide()
        self.original = deepcopy(self.edits.read()) if self.edits else {}

        async def request(progress: Progress) -> Response:
            async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
                return await ask(
                    Model(self.settings, client),
                    question,
                    self.conversation,
                    self.original,
                    opening=self.opening,
                    files=self.files,
                )

        self.activity.start(request, self.receive)

    def receive(self, reply: Response) -> None:
        self.conversation.append(reply.exchange)
        start = self.transcript.document().blockCount() - 1
        self.transcript.appendPlainText(
            f"You\n{reply.exchange.question}\n\nWriter\n{reply.exchange.answer}\n"
        )
        for hit in reply.sources:
            self.transcript.appendPlainText(f"{citation(hit)}\n{hit.text}\n")
        cursor = self.transcript.textCursor()
        cursor.setPosition(self.transcript.document().findBlockByNumber(start).position())
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()
        if self.files and not reply.sources:
            self.status.setText("No matching passages. Try an exact phrase or character name.")
        self.question.clear()
        self.question.setFocus()
        self.pending = reply
        self.preview.setVisible(bool(reply.changes))

    def apply(self) -> None:
        assert self.edits and self.pending
        selected = review(self, self.pending.changes)
        if not selected:
            return
        if self.edits.read() != self.original:
            self.status.setText("Your form changed. Ask again to use the latest version.")
            return
        try:
            self.edits.replace(revised(self.original, selected))
        except ValueError as error:
            self.status.setText(problem(error))
            return
        self.preview.hide()
        self.status.setText("Applied in the editor. Undo is available.")

    def done(self, result: int) -> None:
        if self.activity.busy:
            self.activity.cancel()
            return
        super().done(result)
