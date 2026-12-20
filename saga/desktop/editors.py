"""Small forms for the premise, approved scene briefs and directed edits."""

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHeaderView,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..draft import Replacement, Revision
from ..service import BookRequest
from ..story import Book, Proposal, Record, SceneChapter
from .widgets import area, button, choice, form, label, number, panel, problem, row, scroll


class Editor(QDialog):
    def __init__(self, title: str, parent: QWidget | None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(26, 24, 26, 24)
        self.body.setSpacing(16)
        self.body.addWidget(label(title, "heading"))
        self.setMinimumWidth(520)

    def footer(self, confirm: str) -> None:
        self.error = label("", "error")
        self.error.hide()
        self.body.addWidget(self.error)
        self.body.addLayout(
            row(None, button("Cancel", self.reject), button(confirm, self.accept, "primary"))
        )

    def value(self) -> Record:
        raise NotImplementedError

    def accept(self) -> None:
        try:
            self.value()
        except (ValueError, OSError) as error:
            self.error.setText(problem(error))
            self.error.show()
            return
        super().accept()


class NewStory(Editor):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("New story", parent)
        self.resize(600, 560)
        self.body.addWidget(label("What happens in your story?"))
        self.premise = area(145, "A mapmaker wakes to find the ocean missing from every chart…")
        self.body.addWidget(self.premise)
        fields = form()
        self.voice = QLineEdit()
        self.voice.setPlaceholderText("Optional, e.g. quiet fantasy in first person")
        self.chapters = number(1, 120, 2)
        self.scenes = number(1, 12, 2)
        self.words = number(1, 1_000_000, 1600)
        self.words.setSingleStep(100)
        self.strict = QCheckBox("Require a clear review before acceptance")
        self.revisions = number(0, 5, 1)
        fields.addRow("Voice and style", self.voice)
        fields.addRow("Chapters", self.chapters)
        fields.addRow("Scenes per chapter", self.scenes)
        fields.addRow("Total words", self.words)
        fields.addRow("Automatic revisions", self.revisions)
        fields.addRow(self.strict)
        self.body.addLayout(fields)
        self.body.addStretch()
        self.footer("Create plan")
        self.premise.setFocus()

    def value(self) -> BookRequest:
        premise = self.premise.toPlainText().strip()
        if not premise:
            raise ValueError("Give your story a starting idea.")
        if style := self.voice.text().strip():
            premise += f"\n\nWriting style — {style}"
        return BookRequest(
            premise=premise,
            chapters=self.chapters.value(),
            scenes=self.scenes.value(),
            words=self.words.value(),
            strict=self.strict.isChecked(),
            revisions=self.revisions.value(),
        )


class EditScene(Editor):
    def __init__(self, scenes: list[str], parent: QWidget | None = None) -> None:
        super().__init__("Revise a scene", parent)
        self.resize(660, 600)
        self.original = scenes
        self.edits = scenes.copy()
        self.position = 0
        self.scene = choice([f"Scene {i + 1}" for i in range(len(scenes))])
        self.mode = choice(["Revise with instructions", "Start fresh", "Edit the text myself"])
        self.body.addLayout(row(self.scene, self.mode))
        self.text = area(280)
        self.text.setReadOnly(True)
        self.direction = area(90, "What would you like to change?")
        self.body.addWidget(self.text)
        self.body.addWidget(self.direction)
        self.hint = label("", "muted")
        self.body.addWidget(self.hint)
        self.footer("Apply and review")
        self.scene.currentIndexChanged.connect(self.select)
        self.mode.currentIndexChanged.connect(self.select)
        self.select()

    def select(self) -> None:
        if not self.text.isReadOnly():
            self.edits[self.position] = self.text.toPlainText()
        self.position = self.scene.currentIndex()
        mode = self.mode.currentIndex()
        self.text.setReadOnly(mode != 2)
        self.text.setPlainText((self.edits if mode == 2 else self.original)[self.position])
        self.direction.setVisible(mode != 2)
        self.hint.setText(
            [
                "The writer sees the original scene and your request.",
                "The writer gets the plan and your request, without this version of the scene.",
                "Your exact text will be reviewed without a rewrite.",
            ][mode]
        )

    def value(self) -> Replacement | Revision:
        position = self.scene.currentIndex()
        if self.mode.currentIndex() == 2:
            old = self.original[position]
            if self.text.toPlainText() == old.replace("\r\n", "\n"):
                raise ValueError("Make a change to the scene before submitting it.")
            change = Replacement(scene=position + 1, old=old, new=self.text.toPlainText())
            change.apply(old)
            return change
        if not self.direction.toPlainText().strip():
            raise ValueError("Describe the change you want.")
        return Revision(
            scene=position + 1,
            repair=self.direction.toPlainText(),
            redraft=self.mode.currentIndex() == 1,
        )


def phrases(text: str) -> list[str]:
    return [word.strip() for word in text.splitlines() if word.strip()]


class SceneFields:
    def __init__(self, layout: QVBoxLayout, plan: Proposal, position: int) -> None:
        layout.addWidget(label(f"Scene {position}", "subheading"))
        fields = form()
        self.viewpoint = choice(plan.outline.viewpoints, True)
        self.place = choice(plan.outline.names("place"), True)
        self.start = area(68)
        self.action = area(76)
        self.turn = area(68)
        self.phrases = area(54, "One per line, in order of first appearance")
        fields.addRow("Viewpoint", self.viewpoint)
        fields.addRow("Place", self.place)
        fields.addRow("At the start", self.start)
        fields.addRow("Action", self.action)
        fields.addRow("End on", self.turn)
        fields.addRow("Exact phrases", self.phrases)
        layout.addLayout(fields)

    def load(self, data: dict[str, Any]) -> None:
        self.viewpoint.setCurrentText(data["viewpoint"])
        self.place.setCurrentText(data["place"])
        self.start.setPlainText(data["start"])
        self.action.setPlainText(data["action"])
        self.turn.setPlainText(data["turn"])
        self.phrases.setPlainText("\n".join(data["phrases_in_order"]))

    def data(self) -> dict[str, object]:
        return dict(
            viewpoint=self.viewpoint.currentText(),
            place=self.place.currentText(),
            start=self.start.toPlainText(),
            action=self.action.toPlainText(),
            turn=self.turn.toPlainText(),
            phrases_in_order=phrases(self.phrases.toPlainText()),
        )


class PlanEditor(Editor):
    def __init__(
        self,
        plan: Proposal,
        parent: QWidget | None = None,
        *,
        opening: int = 0,
        save: Callable[[Book], None] | None = None,
    ) -> None:
        super().__init__("Edit story plan", parent)
        if any(not isinstance(item, SceneChapter) for item in plan.outline.chapters):
            raise ValueError(
                "This earlier plan uses chapter beats. Edit its unapproved book.json in a text editor."
            )
        self.resize(780, 690)
        self.save = save
        self.original = plan
        self.opening = opening
        self.chapters = plan.outline.model_dump()["chapters"]
        self.index = -1
        self.tabs = QTabWidget()
        self.body.addWidget(self.tabs)
        general, layout = panel(16)
        fields = form()
        self.title = QLineEdit(plan.outline.title)
        self.words = number(1, 1_000_000, plan.target_words)
        self.premise = area(116)
        self.premise.setPlainText(plan.premise)
        self.voice = area(78)
        self.voice.setPlainText(plan.outline.style)
        self.setting = area(106)
        self.setting.setPlainText(plan.outline.setting)
        fields.addRow("Title", self.title)
        fields.addRow("Total words", self.words)
        fields.addRow("Premise", self.premise)
        fields.addRow("Voice and style", self.voice)
        fields.addRow("Setting", self.setting)
        layout.addLayout(fields)
        layout.addStretch()
        self.tabs.addTab(scroll(general), "Story")
        cast, layout = panel(16)
        layout.addWidget(
            label(
                "Use the same spelling in each scene. Select the characters who may narrate.",
                "muted",
            )
        )
        self.cast = QTableWidget(0, 4)
        self.cast.setHorizontalHeaderLabels(["Name", "Kind", "Description", "Narrates"])
        self.cast.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.cast.setColumnWidth(0, 145)
        self.cast.setColumnWidth(1, 140)
        self.cast.setColumnWidth(3, 86)
        for entity in plan.outline.entities:
            self.add_entry(
                entity.name, entity.kind, entity.description, entity.name in plan.outline.viewpoints
            )
        layout.addWidget(self.cast)
        layout.addLayout(
            row(
                button("Add entry", self.new_entry),
                button("Remove selected", self.remove_entry),
                None,
            )
        )
        self.tabs.addTab(cast, "Characters and places")
        scenes, layout = panel(16)
        self.chapter = choice(
            [f"{i}. {entry['title']}" for i, entry in enumerate(self.chapters, 1)]
        )
        layout.addLayout(row(self.chapter, button("Add chapter", self.append_chapter)))
        self.section, sections = panel(8)
        self.chapter_title = QLineEdit()
        sections.addWidget(label("Chapter title"))
        sections.addWidget(self.chapter_title)
        self.scenes = [SceneFields(sections, plan, i + 1) for i in range(plan.scenes_per_chapter)]
        self.required = area(60, "One per line, anywhere in this chapter")
        self.forbidden = area(60, "One per line, case-insensitive")
        fields = form()
        fields.addRow("Must include", self.required)
        fields.addRow("Must omit", self.forbidden)
        sections.addLayout(fields)
        self.scene_scroll = scroll(self.section)
        layout.addWidget(self.scene_scroll)
        self.tabs.addTab(scenes, "Chapters and scenes")
        if opening:
            for field in (self.premise, self.voice, self.setting, cast):
                field.setEnabled(False)
            self.body.addWidget(
                label(
                    "Only the title, word target and chapters after the copied opening can change.",
                    "muted",
                )
            )
        self.chapter.setCurrentIndex(min(opening, len(self.chapters) - 1))
        self.select(self.chapter.currentIndex())
        self.chapter.currentIndexChanged.connect(self.select)
        self.footer("Save plan")

    def new_entry(self) -> None:
        self.add_entry()

    def add_entry(
        self, name: str = "", kind: str = "character", description: str = "", narrates: bool = False
    ) -> None:
        i = self.cast.rowCount()
        self.cast.insertRow(i)
        self.cast.setRowHeight(i, 46)
        self.cast.setItem(i, 0, QTableWidgetItem(name))
        kinds = choice(["character", "place", "object"])
        kinds.setCurrentText(kind)
        self.cast.setCellWidget(i, 1, kinds)
        self.cast.setItem(i, 2, QTableWidgetItem(description))
        check = QTableWidgetItem()
        check.setCheckState(Qt.CheckState.Checked if narrates else Qt.CheckState.Unchecked)
        self.cast.setItem(i, 3, check)
        self.cast.setCurrentCell(i, 0)

    def remove_entry(self) -> None:
        if self.cast.currentRow() >= 0:
            self.cast.removeRow(self.cast.currentRow())

    def append_chapter(self) -> None:
        if len(self.chapters) >= 120:
            return
        name = f"Chapter {len(self.chapters) + 1}"
        self.chapters.append(
            dict(
                title=name,
                required_phrases=[],
                forbidden_phrases=[],
                scenes=[
                    dict(start="", action="", turn="", viewpoint="", place="", phrases_in_order=[])
                    for _ in self.scenes
                ],
            )
        )
        self.chapter.addItem(name)
        self.chapter.setCurrentIndex(len(self.chapters) - 1)

    def record(self) -> None:
        if self.index >= self.opening:
            self.chapters[self.index] = dict(
                title=self.chapter_title.text(),
                scenes=[s.data() for s in self.scenes],
                required_phrases=phrases(self.required.toPlainText()),
                forbidden_phrases=phrases(self.forbidden.toPlainText()),
            )

    def select(self, i: int) -> None:
        self.record()
        self.index = i
        data = self.chapters[i]
        self.section.setEnabled(i >= self.opening)
        self.chapter_title.setText(data["title"])
        for fields, scene in zip(self.scenes, data["scenes"], strict=True):
            fields.load(scene)
        self.required.setPlainText("\n".join(data["required_phrases"]))
        self.forbidden.setPlainText("\n".join(data["forbidden_phrases"]))
        self.scene_scroll.verticalScrollBar().setValue(0)

    def value(self) -> Book:
        self.record()
        data = self.original.model_dump()
        data["target_words"] = self.words.value()
        data["outline"].update(title=self.title.text(), chapters=self.chapters)
        if not self.opening:
            entities = []
            voices = []
            for i in range(self.cast.rowCount()):
                name_item = self.cast.item(i, 0)
                details = self.cast.item(i, 2)
                narrator = self.cast.item(i, 3)
                assert name_item and details and narrator
                name = name_item.text()
                kinds = self.cast.cellWidget(i, 1)

                assert isinstance(kinds, QComboBox)
                entities.append(
                    dict(name=name, kind=kinds.currentText(), description=details.text())
                )
                if narrator.checkState() == Qt.CheckState.Checked:
                    voices.append(name)
            data.update(premise=self.premise.toPlainText())
            data["outline"].update(
                setting=self.setting.toPlainText(),
                style=self.voice.toPlainText(),
                entities=entities,
                viewpoints=voices,
            )
        return Book.model_validate(data)

    def accept(self) -> None:
        try:
            result = self.value()
            if self.save:
                self.save(result)
        except (ValueError, OSError) as error:
            self.error.setText(problem(error))
            self.error.show()
            return
        QDialog.accept(self)
