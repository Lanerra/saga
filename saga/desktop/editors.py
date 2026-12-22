"""Small forms for the premise, approved scene briefs and directed edits."""

from collections.abc import Callable
from copy import deepcopy
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config.settings import Services
from ..draft import Replacement, Revision
from ..editing import Form, Path, rename
from ..service import BookRequest
from ..story import Book, Proposal, Record, SceneChapter
from .chat import Chat
from .reference import Reference
from .tools import Edits, Inspiration, review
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
        self.chat: Chat | None = None

    def brainstorm(self, settings: Services | None, edits: Edits, opening: int = 0) -> None:
        if not settings:
            self.error.setText("Choose a writer in Settings first.")
            self.error.show()
            return
        if not self.chat:
            self.chat = Chat(self, settings, edits, opening=opening)
            self.chat.activity.changed.connect(self.confirm.setDisabled)
        self.chat.reveal()

    def reference(
        self, settings: Services | None, edits: Edits, path: Path, destination: str
    ) -> None:
        if not settings or (self.chat and self.chat.activity.busy):
            self.error.setText("Finish the current request or choose a writer in Settings.")
            self.error.show()
            return
        dialog = Reference(self, settings, destination)
        if dialog.exec():
            data = deepcopy(edits.read())
            target: Any = data
            for key in path[:-1]:
                target = target[key]
            text = dialog.notes.toPlainText().strip()
            target[path[-1]] = (target[path[-1]].rstrip() + " " + text).strip()
            edits.replace(data)
        dialog.deleteLater()

    def reject(self) -> None:
        if self.chat and self.chat.activity.busy:
            self.chat.activity.cancel()
            return
        super().reject()

    def done(self, result: int) -> None:
        for tool in self.findChildren(QDialog):
            tool.hide()
        super().done(result)

    def footer(self, confirm: str) -> None:
        self.error = label("", "error")
        self.error.hide()
        self.body.addWidget(self.error)
        self.confirm = button(confirm, self.accept, "primary")
        self.body.addLayout(row(None, button("Cancel", self.reject), self.confirm))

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


def length_units() -> QComboBox:
    units = choice(["Words", "Characters"])
    units.setMinimumContentsLength(12)
    units.setToolTip(
        "Characters counts punctuation and excludes whitespace. Useful for Japanese and Chinese."
    )
    return units


class NewStory(Editor):
    def __init__(self, parent: QWidget | None = None, *, settings: Services | None = None) -> None:
        super().__init__("New story", parent)
        self.settings = settings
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
        self.units = length_units()
        self.strict = QCheckBox("Require a clear review before acceptance")
        self.revisions = number(0, 5, 1)
        fields.addRow("Voice and style", self.voice)
        fields.addRow("Chapters", self.chapters)
        fields.addRow("Scenes per chapter", self.scenes)
        fields.addRow("Total length", row(self.words, self.units))
        fields.addRow("Automatic revisions", self.revisions)
        fields.addRow(self.strict)
        self.body.addLayout(fields)
        self.body.addStretch()
        self.inspiration = Inspiration(self, self.insert_name)
        self.edits = Edits(self.form_data, self.load)
        self.premise.textChanged.connect(lambda: self.edits.changed(self.premise))
        self.voice.textChanged.connect(lambda: self.edits.changed(self.voice))
        self.body.addLayout(
            row(
                self.edits.undo,
                self.edits.redo,
                None,
                button(
                    "Image…",
                    lambda: self.reference(self.settings, self.edits, ("premise",), "the premise"),
                ),
                button("Inspiration", self.inspiration.reveal),
                button("Brainstorm", lambda: self.brainstorm(self.settings, self.edits)),
            )
        )
        self.footer("Create plan")
        self.premise.setFocus()

    def use_writer(self, settings: Services) -> None:
        if self.settings != settings:
            if self.chat:
                self.chat.deleteLater()
                self.chat = None
            self.settings = settings

    def insert_name(self, name: str) -> None:
        self.edits.finish()
        self.premise.insertPlainText(name)
        self.edits.finish()

    def form_data(self) -> Form:
        return {"premise": self.premise.toPlainText(), "style": self.voice.text()}

    def load(self, data: Form) -> None:
        self.premise.setPlainText(data["premise"])
        self.voice.setText(data["style"])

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
            length_unit="characters" if self.units.currentIndex() else "words",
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
        settings: Services | None = None,
        previous: list[Proposal] | None = None,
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
        self.units = length_units()
        self.units.setCurrentText(plan.length_unit.capitalize())
        self.premise = area(116)
        self.premise.setPlainText(plan.premise)
        self.voice = area(78)
        self.voice.setPlainText(plan.outline.style)
        self.setting = area(106)
        self.setting.setPlainText(plan.outline.setting)
        fields.addRow("Title", self.title)
        fields.addRow("Total length", row(self.words, self.units))
        fields.addRow("Premise", self.premise)
        fields.addRow("Voice and style", self.voice)
        if opening:
            fields.addRow("Setting", self.setting)
        else:
            image = button(
                "Image…",
                lambda: self.reference(settings, self.edits, ("outline", "setting"), "the setting"),
            )
            fields.addRow("Setting", row(self.setting, image))
        layout.addLayout(fields)
        layout.addStretch()
        self.tabs.addTab(scroll(general), "Story")
        cast, layout = panel(16)
        layout.addWidget(
            label(
                "Double-click a name to rename it across the plan. Select who may narrate.",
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
                button("Rename", self.ask_name),
                button("Remove selected", self.remove_entry),
                button("Image…", lambda: self.catalog_image(settings)),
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
        self.inspiration = Inspiration(self, self.insert_name)
        self.edits = Edits(self.form_data, self.load)
        self.previous = previous or []
        self.history = button("History", self.browse)
        self.history.setEnabled(bool(previous))
        self.body.addLayout(
            row(
                self.edits.undo,
                self.edits.redo,
                self.history,
                None,
                button("Inspiration", self.suggest),
                button("Brainstorm", lambda: self.brainstorm(settings, self.edits, self.opening)),
            )
        )
        self.footer("Save plan")
        self.cast.itemChanged.connect(self.cast_changed)
        self.cast.cellDoubleClicked.connect(self.double_click)
        for text in self.tabs.findChildren(QPlainTextEdit):
            text.textChanged.connect(self.watcher(text))
        for line in (self.title, self.chapter_title):
            line.textChanged.connect(self.watcher(line))
        self.words.valueChanged.connect(self.watcher(self.words))
        self.units.currentIndexChanged.connect(self.watcher(self.units))
        for scene in self.scenes:
            for combo in (scene.place, scene.viewpoint):
                combo.currentTextChanged.connect(self.watcher(combo))
        self.tabs.currentChanged.connect(self.refresh_choices)

    def catalog_image(self, settings: Services | None) -> None:
        position = self.cast.currentRow()
        if position < 0:
            self.error.setText("Select a character, place or object first.")
            self.error.show()
            return
        self.reference(
            settings,
            self.edits,
            ("outline", "entities", position, "description"),
            "the selected description",
        )

    def watcher(self, widget: QWidget) -> Callable[[], None]:
        def watch() -> None:
            if self.index >= 0:
                self.edits.changed((widget, self.index))

        return watch

    def cast_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 3:
            self.refresh_choices()
        self.edits.changed()

    def refresh_choices(self) -> None:
        if self.opening or self.index < 0 or self.edits.loading:
            return
        data = self.form_data()["outline"]
        places = [item["name"] for item in data["entities"] if item["kind"] == "place"]
        for scene in self.scenes:
            for combo, names in ((scene.place, places), (scene.viewpoint, data["viewpoints"])):
                current = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(names)
                combo.setCurrentText(current)
                combo.blockSignals(False)

    def browse(self) -> None:
        labels = [
            f"{i} save(s) ago — {plan.outline.title}" for i, plan in enumerate(self.previous, 1)
        ]
        item, ok = QInputDialog.getItem(self, "Plan history", "Load into editor", labels, 0, False)
        if ok:
            self.edits.replace(self.previous[labels.index(item)].model_dump())

    def suggest(self) -> None:
        entries = self.form_data()["outline"]["entities"]
        self.inspiration.excluded = [entry["name"] for entry in entries]
        i = self.cast.currentRow()
        if self.tabs.currentIndex() == 1 and i >= 0:
            self.inspiration.category.setCurrentText(
                {"character": "Person", "place": "Place", "object": "Thing"}[entries[i]["kind"]]
            )
        if self.inspiration.name.text() in self.inspiration.excluded:
            self.inspiration.generate()
        self.inspiration.reveal()

    def insert_name(self, name: str) -> None:
        self.edits.finish()
        tab = self.tabs.currentIndex()
        if tab == 0:
            self.title.setText(name)
        elif tab == 2 and self.index >= self.opening:
            self.chapter_title.setText(name)
        elif tab == 1 and not self.opening:
            if self.cast.currentRow() < 0:
                self.new_entry()
            self.rename_selected(name)
        else:
            self.error.setText("The copied opening is read-only.")
            self.error.show()
        self.edits.finish()

    def double_click(self, i: int, column: int) -> None:
        if column == 0:
            self.ask_name()

    def ask_name(self) -> None:
        item = self.cast.item(self.cast.currentRow(), 0)
        if item:
            name, ok = QInputDialog.getText(self, "Rename", "New name", text=item.text())
            if ok and name != item.text():
                self.rename_selected(name)

    def rename_selected(self, name: str) -> None:
        i = self.cast.currentRow()
        data = deepcopy(self.form_data())
        old = data["outline"]["entities"][i]["name"]
        self.error.hide()
        if not old:
            item = self.cast.item(i, 0)
            assert item
            item.setText(name)
            self.refresh_choices()
            return
        try:
            selected = review(self, rename(data, old, name))
            if selected:
                for change in selected:
                    change.apply(data)
                self.edits.replace(data)
        except ValueError as error:
            self.error.setText(problem(error))
            self.error.show()

    def load(self, data: Form) -> None:
        outline = data["outline"]
        self.title.setText(outline["title"])
        self.words.setValue(data["target_words"])
        self.units.setCurrentText(data["length_unit"].capitalize())
        self.premise.setPlainText(data["premise"])
        self.voice.setPlainText(outline["style"])
        self.setting.setPlainText(outline["setting"])
        selected = self.cast.currentRow()
        self.cast.setRowCount(0)
        for entry in outline["entities"]:
            self.add_entry(**entry, narrates=entry["name"] in outline["viewpoints"])
        self.cast.setCurrentCell(min(selected, self.cast.rowCount() - 1), 0)
        position = min(self.index, len(outline["chapters"]) - 1)
        self.index = -1
        self.chapters = outline["chapters"]
        self.chapter.blockSignals(True)
        self.chapter.clear()
        self.chapter.addItems([f"{i}. {c['title']}" for i, c in enumerate(self.chapters, 1)])
        self.chapter.setCurrentIndex(position)
        self.chapter.blockSignals(False)
        for scene in self.scenes:
            scene.viewpoint.clear()
            scene.viewpoint.addItems(outline["viewpoints"])
            scene.place.clear()
            scene.place.addItems([e["name"] for e in outline["entities"] if e["kind"] == "place"])
        self.select(position)

    def new_entry(self) -> None:
        self.add_entry()
        self.edits.changed()

    def add_entry(
        self, name: str = "", kind: str = "character", description: str = "", narrates: bool = False
    ) -> None:
        i = self.cast.rowCount()
        self.cast.blockSignals(True)
        self.cast.insertRow(i)
        self.cast.setRowHeight(i, 46)
        item = QTableWidgetItem(name)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.cast.setItem(i, 0, item)
        kinds = choice(["character", "place", "object"])
        kinds.setCurrentText(kind)
        self.cast.setCellWidget(i, 1, kinds)
        self.cast.setItem(i, 2, QTableWidgetItem(description))
        check = QTableWidgetItem()
        check.setCheckState(Qt.CheckState.Checked if narrates else Qt.CheckState.Unchecked)
        self.cast.setItem(i, 3, check)
        self.cast.setCurrentCell(i, 0)
        self.cast.blockSignals(False)
        kinds.currentIndexChanged.connect(self.kind_changed)

    def kind_changed(self) -> None:
        self.edits.changed()
        self.refresh_choices()

    def remove_entry(self) -> None:
        if self.cast.currentRow() >= 0:
            self.cast.removeRow(self.cast.currentRow())
            self.edits.changed()
            self.refresh_choices()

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
        self.edits.changed()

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
        self.index = -1
        data = self.chapters[i]
        self.section.setEnabled(i >= self.opening)
        self.chapter_title.setText(data["title"])
        for fields, scene in zip(self.scenes, data["scenes"], strict=True):
            fields.load(scene)
        self.required.setPlainText("\n".join(data["required_phrases"]))
        self.forbidden.setPlainText("\n".join(data["forbidden_phrases"]))
        self.scene_scroll.verticalScrollBar().setValue(0)
        self.index = i

    def form_data(self) -> Form:
        self.record()
        data = self.original.model_dump(exclude={"outline": {"chapters"}})
        data["target_words"] = self.words.value()
        data["length_unit"] = self.units.currentText().lower()
        data["outline"].update(title=self.title.text(), chapters=self.chapters.copy())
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
        return data

    def value(self) -> Book:
        return Book.model_validate(self.form_data())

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
