"""Small editor tools shared by story setup and plan editing."""

from collections.abc import Callable
from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QLineEdit, QVBoxLayout, QWidget

from ..editing import PARTS, Change, Form, inspire
from .widgets import button, choice, label, panel, row, scroll


class Floating(QDialog):
    def __init__(self, parent: QWidget, title: str) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle(title)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 16)
        self.body.setSpacing(12)
        self.body.addWidget(label(title, "subheading"))

    def reveal(self) -> None:
        if not self.isVisible():
            parent = self.parentWidget()
            assert parent
            frame = parent.frameGeometry()
            bounds = parent.screen().availableGeometry()
            self.show()
            x = frame.right() + 10
            if x + self.width() > bounds.right():
                x = frame.left() - self.width() - 10
            self.move(
                max(bounds.left(), x),
                max(bounds.top(), min(frame.top(), bounds.bottom() - self.height())),
            )
        self.raise_()
        self.activateWindow()


class Inspiration(Floating):
    def __init__(self, parent: QWidget, insert: Callable[[str], None]) -> None:
        super().__init__(parent, "Inspiration")
        self.insert = insert
        self.category = choice([key.title() for key in PARTS])
        self.name = QLineEdit()
        self.name.setReadOnly(True)
        self.name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.body.addLayout(row(self.category, button("Generate", self.generate)))
        self.body.addWidget(self.name)
        self.body.addWidget(button("Insert", self.use, "primary"))
        self.excluded: list[str] = []
        self.category.currentIndexChanged.connect(self.generate)
        self.generate()

    def generate(self) -> None:
        self.name.setText(
            inspire(self.category.currentText().lower(), [*self.excluded, self.name.text()])
        )

    def use(self) -> None:
        self.insert(self.name.text())


def review(parent: QWidget, changes: list[Change]) -> list[Change]:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Review changes")
    dialog.resize(600, 510)
    body = QVBoxLayout(dialog)
    body.addWidget(label("Choose changes to apply together. Linked names stay in sync.", "muted"))
    content, layout = panel(12, 8)
    checks = []
    for change in changes:
        check = QCheckBox(change.label)
        check.setChecked(True)
        check.setEnabled(not change.required)
        checks.append(check)
        layout.addWidget(check)
        layout.addWidget(label("Before  ·  " + change.before, "muted"))
        layout.addWidget(label("After    ·  " + change.after))
        layout.addSpacing(8)
    layout.addStretch()
    body.addWidget(scroll(content))
    body.addLayout(
        row(
            None,
            button("Cancel", dialog.reject),
            button("Apply selected", dialog.accept, "primary"),
        )
    )
    if not dialog.exec():
        return []
    return [change for change, check in zip(changes, checks, strict=True) if check.isChecked()]


class Edits:
    """Group typing in a single field and keep compound edits indivisible."""

    def __init__(self, read: Callable[[], Form], load: Callable[[Form], None]) -> None:
        self.read = read
        self.load = load
        self.past: list[Form] = []
        self.future: list[Form] = []
        self.undo = button("Undo", self.back)
        self.redo = button("Redo", self.forward)
        self.last: object = None
        self.loading = False
        self.current = read()
        self.refresh()

    def refresh(self) -> None:
        self.undo.setEnabled(bool(self.past))
        self.redo.setEnabled(bool(self.future))

    def changed(self, field: object = None) -> None:
        if self.loading:
            return
        value = self.read()
        if value != self.current:
            if field is None or field != self.last:
                self.past = [*self.past[-39:], self.current]
            self.future.clear()
            self.current = value
            self.last = field
            self.refresh()

    def finish(self) -> None:
        self.current = self.read()
        self.last = None

    def replace(self, value: Form) -> None:
        self.finish()
        if value != self.current:
            self.past = [*self.past[-39:], self.current]
            self.future.clear()
            self.restore(value)

    def restore(self, value: Form) -> None:
        self.loading = True
        try:
            self.load(deepcopy(value))
            self.current = value
            self.refresh()
        finally:
            self.loading = False

    def back(self) -> None:
        if self.past:
            self.finish()
            self.future.append(self.current)
            self.restore(self.past.pop())

    def forward(self) -> None:
        if self.future:
            self.finish()
            self.past.append(self.current)
            self.restore(self.future.pop())
