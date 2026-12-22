"""Review the offline assessment and rebuild accepted memory in a separate book."""

from pathlib import Path

import httpx
from PySide6.QtWidgets import QCheckBox, QDialog, QRadioButton, QVBoxLayout, QWidget

from ..content import ContentManager
from ..model import Model
from ..repair import RepairReport, repair, staging
from ..service import graph_driver
from ..story import checksum
from .jobs import Operation, Progress
from .managed import ManagedGraph
from .profiles import Profile, Shelf
from .widgets import button, label, row


def destination(shelf: Shelf, report: RepairReport, full: bool, force: bool) -> Path:
    """Rediscover interrupted copies without sharing profiles with completed copies."""
    index = 0
    while True:
        key = f"{report.source}/{full}/{force}/{index}"
        path = shelf.books / checksum(key.encode())[:32]
        if not path.exists() and (staging(path).exists() or not shelf.profile_path(path).exists()):
            return path
        index += 1


class RepairDialog(QDialog):
    def __init__(
        self,
        shelf: Shelf,
        report: RepairReport,
        original: Profile | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Repair story memory")
        self.setMinimumWidth(495)
        self.shelf = shelf
        self.report = report
        self.original = original
        self.defaults = shelf.defaults() if original and not original.managed else None
        body = QVBoxLayout(self)
        body.setContentsMargins(22, 20, 22, 20)
        body.setSpacing(8)
        body.addWidget(label("Repair story memory", "subheading"))
        body.addLayout(
            row(
                label(
                    f"Chapters checked   ·   {report.chapters}\nScenes checked   ·   {report.scenes}"
                ),
                label(
                    f"Affected chapters   ·   {len(report.affected)}\nMissing references   ·   {report.missing}"
                ),
            )
        )
        body.addSpacing(6)
        self.full = QRadioButton("Full repair")
        self.quick = QRadioButton("Quick repair")
        self.force = QCheckBox("Force")
        self.summary = label("", "muted")
        body.addWidget(self.full)
        body.addWidget(self.summary)
        body.addWidget(self.quick)
        self.quick.setEnabled(not report.needs_facts)
        quick_hint = (
            f"A fact in chapter {report.needs_facts} needs new evidence. Choose Full repair."
            if report.needs_facts
            else "Rebuild name links without a model. Keep existing facts."
        )
        body.addWidget(label(quick_hint, "muted"))
        body.addWidget(self.force)
        body.addWidget(
            label("Include all accepted chapters, even if no links are missing.", "muted")
        )
        self.external = QCheckBox("Use the external database in Settings")
        self.external.setVisible(
            original is not None
            and self.defaults is not None
            and bool(self.defaults.neo4j_uri)
            and (self.defaults.neo4j_uri, self.defaults.neo4j_database.casefold())
            != (original.services.neo4j_uri, original.services.neo4j_database.casefold())
        )
        body.addWidget(self.external)
        self.details = label("", "muted")
        body.addWidget(self.details)
        body.addWidget(label("SAGA opens a separate copy. Your original book stays intact."))
        self.start = button("Repair", self.accept, "primary")
        body.addLayout(row(None, button("Cancel", self.reject), self.start))
        self.full.setChecked(True)
        for full, force in ((True, False), (True, True), (False, False), (False, True)):
            if not full and not self.quick.isEnabled():
                continue
            if staging(destination(shelf, report, full, force)).exists():
                self.quick.setChecked(not full)
                self.force.setChecked(force)
                break
        for option in (self.full, self.force, self.external):
            option.toggled.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        full = self.full.isChecked()
        force = self.force.isChecked()
        count = self.report.chapters if force else len(self.report.affected)
        self.summary.setText(
            "Rebuild name links and send "
            + (f"{count} chapter{'s' if count != 1 else ''}" if count else "affected chapters")
            + " to the book’s writer to extract facts again."
        )
        self.path = destination(self.shelf, self.report, full, force)
        resume = staging(self.path).exists()
        self.start.setText("Resume repair" if resume else "Repair")
        self.start.setEnabled(not self.report.blocked and (force or bool(self.report.affected)))
        self.external.setEnabled(not resume)
        if resume:
            self.external.setChecked(False)
        if self.report.blocked:
            self.details.setText(self.report.blocked)
            return
        if not self.start.isEnabled():
            self.details.setText("No missing links found. Select Force to rebuild anyway.")
            return
        target = "A new private graph on this computer."
        if resume:
            target = "Continue with the saved graph for this copy."
        elif self.external.isChecked() and self.defaults:
            target = f"Use an empty database at {self.defaults.neo4j_uri} · {self.defaults.neo4j_database}."
        if full:
            assert self.original
            writer = self.original.services
            target += f"\nWriter  ·  {writer.model} at {writer.text_url}"
        self.details.setText(target)

    def operation(self, source: ContentManager, server: ManagedGraph) -> Operation[Path]:
        assert self.original and self.start.isEnabled()
        shelf = self.shelf
        original = self.original.services
        path = self.path
        external = self.defaults if self.external.isChecked() else None
        full, force = self.full.isChecked(), self.force.isChecked()
        expected = self.report.source
        resume = staging(path).exists()

        async def run(progress: Progress) -> Path:
            if resume:
                profile = Profile.load(shelf.profile_path(path)).with_writer(original)
            else:
                if external:
                    settings = Profile(services=external).with_writer(original).services
                else:
                    settings = original.model_copy(update={"neo4j_uri": None})
                profile = shelf.bind(path, settings)
            progress("Opening the graph for the repaired copy…")
            server.open(profile, create=not resume)
            async with (
                httpx.AsyncClient(trust_env=False, timeout=None) as client,
                graph_driver(profile.services) as driver,
            ):
                await repair(
                    source,
                    ContentManager(path),
                    original,
                    Model(profile.services, client),
                    driver,
                    progress,
                    full=full,
                    force=force,
                    expected=expected,
                )
            return path

        return run
