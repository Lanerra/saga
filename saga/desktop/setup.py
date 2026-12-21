"""Guided, explicit connection checks before storing a desktop profile."""

from weakref import proxy

import httpx
from pydantic import SecretStr
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLineEdit,
    QStackedWidget,
    QWidget,
)

from ..config.settings import EmbeddingProtocol, Services
from ..service import graph_driver
from .connections import available, check_embeddings, check_writer
from .jobs import Activity, Progress
from .managed import ManagedGraph, programs
from .profiles import Shelf
from .theme import illustration
from .widgets import button, choice, form, label, number, panel, problem, row, scroll

PROVIDERS = {
    "Ollama": "http://127.0.0.1:11434/v1",
    "LM Studio": "http://127.0.0.1:1234/v1",
    "llama.cpp": "http://127.0.0.1:8080/v1",
    "Custom OpenAI-compatible": "",
}

PROTOCOLS: dict[str, EmbeddingProtocol] = {
    "Automatic": "auto",
    "Ollama": "ollama",
    "OpenAI-compatible": "openai",
}


def password(value: SecretStr) -> QLineEdit:
    control = QLineEdit(value.get_secret_value())
    control.setEchoMode(QLineEdit.EchoMode.Password)
    control.setPlaceholderText("Optional")
    return control


def temperature(value: float) -> QDoubleSpinBox:
    control = QDoubleSpinBox()
    control.setRange(0, 10)
    control.setSingleStep(0.1)
    control.setValue(value)
    return control


class Endpoint(QWidget):
    def __init__(
        self, setup: "Setup", address: str, model: str, key: SecretStr, *, embeddings: bool = False
    ) -> None:
        super().__init__()
        self.setup = proxy(setup)
        self.embeddings = embeddings
        self.url = QLineEdit(address)
        self.key = password(key)
        self.models = choice([model] if model else [], True)
        line = self.models.lineEdit()
        assert line
        line.setPlaceholderText("Choose or enter a name")
        layout = form()
        self.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addRow("Embedding address" if embeddings else "Server address", self.url)
        if embeddings:
            self.protocol = choice(list(PROTOCOLS))
            layout.addRow("Protocol", self.protocol)
        layout.addRow("API key", self.key)
        models = row(self.models, button("Find models", self.fetch))
        models.setStretch(0, 1)
        layout.addRow("Model", models)
        self.url.textEdited.connect(self.reset)

    def reset(self) -> None:
        self.key.clear()
        self.models.clear()

    def fetch(self) -> None:
        url = self.url.text().strip()
        key = SecretStr(self.key.text())
        protocol = PROTOCOLS[self.protocol.currentText()] if self.embeddings else "auto"

        async def request(progress: Progress) -> list[str]:
            progress("Looking for models…")
            async with httpx.AsyncClient(trust_env=False) as client:
                return await available(
                    client, url, key, embeddings=self.embeddings, protocol=protocol
                )

        self.setup.activity.start(request, self.loaded)

    def loaded(self, models: list[str]) -> None:
        if not models:
            raise ValueError("No models found. Load a model on the server and try again.")
        previous = self.models.currentText()
        self.models.clear()
        self.models.addItems(models)
        if previous in models:
            self.models.setCurrentText(previous)
        self.setup.status.setText(
            f"Found {len(models)} model{'s' if len(models) != 1 else ''}. Choose one above."
        )
        if len(models) > 1:
            self.models.showPopup()


class Setup(QDialog):
    def __init__(self, shelf: Shelf, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.shelf = shelf
        self.setWindowTitle("SAGA · Settings")
        self.resize(850, 606)
        self.setMinimumSize(700, 490)
        layout = QHBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        side, left = panel(24)
        side.setObjectName("sidebar")
        side.setFixedWidth(238)
        left.addWidget(label("SAGA", "wordmark"))
        left.addSpacing(18)
        self.step = label("01   /   WRITING MODEL", "kicker")
        left.addWidget(self.step)
        self.side_note = label(
            "Choose the model that will plan, write and review your story.", "aside"
        )
        left.addWidget(self.side_note)
        left.addStretch()
        self.art = label("")
        self.art.setObjectName("landscape")
        self.art.setFixedHeight(188)
        illustration(self.art, 190)
        left.addWidget(self.art)
        layout.addWidget(side)
        page, body = panel(28, 12)
        layout.addWidget(page, 1)
        self.heading = label("Connect a writing model", "heading")
        body.addWidget(self.heading)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        saved = shelf.defaults()
        current = saved or Services(model="writer", text_url=PROVIDERS["Ollama"])
        writing, fields = panel(2)
        fields.addWidget(
            label(
                "Start your model server, then choose a model. SAGA sends your story to the selected server.",
                "muted",
            )
        )
        self.provider = choice(list(PROVIDERS))
        self.provider.setCurrentText(
            next(
                (k for k, v in PROVIDERS.items() if v == current.text_url),
                "Custom OpenAI-compatible",
            )
        )
        group = form()
        provider = label("Provider")
        provider.setMinimumWidth(self.writer_label_width())
        group.addRow(provider, self.provider)
        fields.addLayout(group)
        self.writer = Endpoint(
            self, current.text_url, saved.model if saved else "", current.api_key
        )
        fields.addWidget(self.writer)
        self.provider.currentTextChanged.connect(self.change_provider)
        self.advanced = QCheckBox("Advanced generation settings")
        fields.addWidget(self.advanced)
        options = QWidget()
        options.hide()
        self.advanced.toggled.connect(options.setVisible)
        values = form()
        values.setContentsMargins(0, 0, 0, 0)
        options.setLayout(values)
        self.planning = temperature(current.planning_temperature)
        self.prose = temperature(current.prose_temperature)
        self.review = temperature(current.review_temperature)
        self.tokens = number(1, 10_000_000, current.max_tokens)
        self.request_limit = number(1, 1_000_000_000, current.max_request_bytes)
        self.timeout = number(0, 86_400, int(current.timeout_seconds))
        self.timeout.setSpecialValueText("No limit")
        self.timeout.setToolTip(
            "Set to 0 to wait for the writer until it replies or you choose Stop."
        )
        self.reset_limits = button("Reset output and timeout", self.restore_limits)
        values.addRow("Planning temperature", self.planning)
        values.addRow("Writing temperature", self.prose)
        values.addRow("Review temperature", self.review)
        values.addRow("Request limit (bytes)", self.request_limit)
        values.addRow("Output limit (tokens)", self.tokens)
        values.addRow("Timeout (seconds)", self.timeout)
        values.addRow("", self.reset_limits)
        fields.addWidget(options)
        fields.addStretch()
        self.pages.addWidget(scroll(writing))
        storage, fields = panel(2)
        fields.addWidget(
            label(
                "Each book needs its own graph. Use private local storage to let SAGA manage this for you.",
                "muted",
            )
        )
        self.external = QCheckBox("Use my own Neo4j server")
        fields.addWidget(self.external)
        external = QWidget()
        values = form()
        external.setLayout(values)
        values.setContentsMargins(0, 0, 0, 0)
        self.bolt = QLineEdit(current.neo4j_uri or "bolt://127.0.0.1:7687")
        self.database = QLineEdit(current.neo4j_database)
        self.user = QLineEdit(current.neo4j_user)
        self.secret = password(current.neo4j_password)
        self.secret.setPlaceholderText("Required")
        self.bolt.textEdited.connect(self.secret.clear)
        values.addRow("Bolt address", self.bolt)
        values.addRow("Database", self.database)
        values.addRow("User", self.user)
        values.addRow("Password", self.secret)
        fields.addWidget(external)
        external.hide()
        self.external.toggled.connect(external.setVisible)
        self.external.setChecked(bool(current.neo4j_uri))
        fields.addWidget(label("Semantic search", "subheading"))
        fields.addWidget(
            label(
                "Find earlier passages by meaning. Without embeddings you can still look up names and exact phrases. "
                "Enter an Ollama address, or an OpenAI-compatible address ending in /v1.",
                "muted",
            )
        )
        self.semantic = QCheckBox("Enable embeddings")
        fields.addWidget(self.semantic)
        self.embedding = Endpoint(
            self,
            current.embedding_url or "http://127.0.0.1:11434",
            current.embedding_model or "qwen3-embedding:0.6b",
            current.embedding_key,
            embeddings=True,
        )
        self.embedding.protocol.setCurrentIndex(
            list(PROTOCOLS.values()).index(current.embedding_protocol)
        )
        fields.addWidget(self.embedding)
        self.embedding.hide()
        self.semantic.toggled.connect(self.embedding.setVisible)
        self.semantic.setChecked(bool(current.embedding_url))
        fields.addWidget(
            label(
                "Settings and keys are stored in private files on this computer. Existing books keep their approved connections.",
                "muted",
            )
        )
        fields.addStretch()
        self.pages.addWidget(scroll(storage))
        self.status = label("", "message")
        body.addWidget(self.status)
        self.back = button("Cancel" if saved else "Work offline", self.previous)
        self.next = button("Test and continue", self.advance, "primary")
        self.stop = button("Stop", self.cancel)
        self.stop.hide()
        body.addLayout(row(self.back, None, self.stop, self.next))
        self.activity = Activity(self)
        self.activity.changed.connect(self.busy)
        self.activity.failed.connect(self.status.setText)
        self.activity.progress.connect(self.status.setText)
        self.checked: Services | None = None
        self.writer.models.setFocus()

    def writer_label_width(self) -> int:
        return self.fontMetrics().horizontalAdvance("Server address")

    def change_provider(self, name: str) -> None:
        self.writer.reset()
        self.writer.url.setText(PROVIDERS[name])
        self.status.clear()

    def restore_limits(self) -> None:
        defaults = Services(model="writer")
        self.tokens.setValue(defaults.max_tokens)
        self.timeout.setValue(int(defaults.timeout_seconds))

    def busy(self, working: bool) -> None:
        self.pages.setDisabled(working)
        self.stop.setVisible(working)
        self.stop.setEnabled(working)
        self.next.setDisabled(working)
        self.back.setDisabled(working)

    def cancel(self) -> None:
        self.stop.setEnabled(False)
        self.activity.cancel()
        self.status.setText("Stopping…")

    def reject(self) -> None:
        if self.activity.busy:
            self.cancel()
        else:
            super().reject()

    def previous(self) -> None:
        if self.pages.currentIndex() == 0:
            self.reject()
            return
        self.pages.setCurrentIndex(0)
        self.back.setText("Cancel")
        self.next.setText("Test and continue")
        self.heading.setText("Connect a writing model")
        self.step.setText("01   /   WRITING MODEL")
        self.side_note.setText("Choose the model that will plan, write and review your story.")
        self.status.clear()

    def settings(self) -> Services:
        if not self.writer.models.currentText().strip():
            raise ValueError("Choose a writing model or type its name first.")
        return Services(
            model=self.writer.models.currentText().strip(),
            text_url=self.writer.url.text().strip(),
            api_key=SecretStr(self.writer.key.text()),
            planning_temperature=self.planning.value(),
            prose_temperature=self.prose.value(),
            review_temperature=self.review.value(),
            max_tokens=self.tokens.value(),
            max_request_bytes=self.request_limit.value(),
            timeout_seconds=self.timeout.value(),
        )

    def advance(self) -> None:
        if self.pages.currentIndex() == 0:
            try:
                settings = self.settings()
            except ValueError as error:
                self.status.setText(problem(error))
                return

            async def check(progress: Progress) -> Services:
                progress("Testing a short structured response…")
                async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
                    return await check_writer(client, settings)

            self.activity.start(check, self.connected)
        else:
            self.storage()

    def connected(self, settings: Services) -> None:
        self.checked = settings
        self.pages.setCurrentIndex(1)
        self.next.setText("Check and save")
        self.back.setText("Back")
        self.heading.setText("Choose story memory")
        self.step.setText("02   /   STORY MEMORY")
        self.side_note.setText(f"{settings.model} returned a valid structured response.")
        self.status.clear()

    def storage(self) -> None:
        assert self.checked
        writer = self.checked
        external = self.external.isChecked()
        semantic = self.semantic.isChecked()
        credentials = dict(
            neo4j_uri=self.bolt.text().strip(),
            neo4j_user=self.user.text(),
            neo4j_database=self.database.text(),
            neo4j_password=SecretStr(self.secret.text()),
        )
        url = self.embedding.url.text().strip()
        model = self.embedding.models.currentText().strip()
        key = SecretStr(self.embedding.key.text())
        protocol = PROTOCOLS[self.embedding.protocol.currentText()]

        async def check(progress: Progress) -> Services:
            settings = writer
            if external:
                progress("Checking the selected database…")
                settings = Services.model_validate({**writer.model_dump(), **credentials})
                if not settings.neo4j_password:
                    raise ValueError("Enter the database password.")
                async with graph_driver(settings) as driver:
                    await driver.execute_query("RETURN 1", database_=settings.neo4j_database)
            else:
                programs(ManagedGraph(self.shelf).runtime)
            if semantic:
                progress("Checking embeddings and measuring vector size…")
                async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
                    settings = await check_embeddings(
                        client, settings, url, model, key, protocol=protocol
                    )
            return settings

        self.activity.start(check, self.finish)

    def finish(self, settings: Services) -> None:
        self.shelf.save(settings)
        self.accept()
