"""Review the destination and description before inserting an image reference."""

from pathlib import Path

import httpx
from PySide6.QtWidgets import QCheckBox, QDialog, QFileDialog, QVBoxLayout, QWidget

from ..config.settings import Services
from ..model import Model
from ..vision import describe, detect
from .jobs import Activity, Progress
from .widgets import area, button, label, row


class Reference(QDialog):
    def __init__(self, parent: QWidget, settings: Services, destination: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Image reference")
        self.resize(510, 420)
        self.settings = settings
        self.image: Path | None = None
        self.activity = Activity(self)
        self.activity.failed.connect(self.status_error)
        self.activity.changed.connect(self.busy)
        body = QVBoxLayout(self)
        body.setSpacing(12)
        body.addWidget(label("Image reference", "subheading"))
        body.addWidget(
            label(
                f"Analyze sends a resized copy to {settings.model} at {settings.text_url}. Only the text you insert goes into {destination}.",
                "muted",
            )
        )
        self.status = label("Checking vision…", "muted")
        body.addWidget(self.status)
        self.confirm = QCheckBox("I know this writer accepts images")
        self.confirm.hide()
        body.addWidget(self.confirm)
        self.choose = button("Choose image…", self.select)
        self.analyze = button("Analyze", self.run)
        self.analyze.setEnabled(False)
        self.filename = label("")
        body.addLayout(row(self.choose, self.filename, None, self.analyze))
        self.notes = area(140, "Review and edit the description here.")
        body.addWidget(self.notes)
        self.insert = button("Insert description", self.accept, "primary")
        self.insert.setEnabled(False)
        self.notes.textChanged.connect(self.update_insert)
        self.stop = button("Stop", self.activity.cancel)
        body.addLayout(row(None, self.stop, button("Cancel", self.reject), self.insert))
        self.activity.start(self.probe, self.ready)

    async def probe(self, progress: Progress) -> bool | None:
        async with httpx.AsyncClient(trust_env=False) as client:
            return await detect(Model(self.settings, client))

    def ready(self, supported: bool | None) -> None:
        self.status.setText(
            {
                True: "Vision supported",
                False: "This writer cannot see images.",
                None: "Vision support unknown.",
            }[supported]
        )
        self.confirm.setVisible(supported is None)
        self.choose.setEnabled(supported is not False)

    def update_insert(self) -> None:
        self.insert.setEnabled(not self.activity.busy and bool(self.notes.toPlainText().strip()))

    def busy(self, working: bool) -> None:
        self.stop.setVisible(working)
        self.choose.setDisabled(working)
        self.confirm.setDisabled(working)
        self.analyze.setEnabled(not working and self.image is not None)
        self.notes.setReadOnly(working)
        self.update_insert()

    def status_error(self, message: str) -> None:
        self.status.setText("Stopped." if message.startswith("Stopped.") else message)
        if self.image is None:
            self.choose.setEnabled(False)

    def select(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose reference", "", "Images (*.png *.jpg *.jpeg *.PNG *.JPG *.JPEG)"
        )
        if path:
            self.notes.clear()
            self.image = Path(path)
            self.filename.setText(self.image.name)
            self.analyze.setEnabled(True)

    def run(self) -> None:
        path = self.image
        assert path
        confirmed = self.confirm.isChecked()
        if self.confirm.isVisible() and not confirmed:
            self.status.setText("Confirm vision support before sending an image.")
            return
        self.status.setText("Analyzing…")

        async def analyze(progress: Progress) -> str:
            async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
                return await describe(Model(self.settings, client), path, confirmed=confirmed)

        self.activity.start(analyze, self.show_notes)

    def show_notes(self, description: str) -> None:
        self.status.setText("Check the description before inserting.")
        self.notes.setPlainText(description)

    def done(self, result: int) -> None:
        if self.activity.busy:
            self.activity.cancel()
            return
        super().done(result)
