"""The writer's library and contextual actions for one open book."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import httpx
from PySide6.QtCore import QStandardPaths, Qt, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QStackedWidget,
    QWidget,
)

from ..content import ContentManager, decode, replace_private
from ..draft import Action, Replacement, Revision
from ..history import history
from ..memory import Passage
from ..model import Model
from ..service import propose, save_plan, search
from ..story import Book, Proposal
from .books import delete_book, has_plan, shelved, snapshot, unfinished_repairs, work_on
from .chat import Chat
from .editors import EditScene, NewStory, PlanEditor
from .jobs import Activity, Progress
from .managed import ManagedGraph
from .profiles import Shelf
from .reader import Reader, render_hits
from .repair import RepairDialog
from .setup import Setup
from .theme import apply_theme, illustration
from .widgets import BookTitle, button, label, panel, problem, row

SHELVED = Qt.ItemDataRole.UserRole + 1


class Window(QMainWindow):
    def __init__(self, shelf: Shelf) -> None:
        super().__init__()
        self.shelf = shelf
        self.server = ManagedGraph(shelf)
        self.activity = Activity(self)
        self.idea: NewStory | None = None
        self.planning = False
        self.setWindowTitle("SAGA")
        self.setMinimumSize(915, 575)
        self.resize(1120, 760)
        container = QWidget()
        self.setCentralWidget(container)
        self.side, rail = panel(18)
        self.side.setObjectName("sidebar")
        self.side.setFixedWidth(226)
        rail.addWidget(label("SAGA", "wordmark"))
        rail.addSpacing(8)
        rail.addWidget(button("＋   New story", self.create_story, "new"))
        rail.addSpacing(12)
        rail.addWidget(label("YOUR LIBRARY", "kicker"))
        self.library = QListWidget()
        self.library.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.library.itemClicked.connect(self.choose_book)
        self.library.itemActivated.connect(self.choose_book)
        rail.addWidget(self.library, 1)
        rail.addWidget(button("Open folder…", self.open_folder))
        self.delete = button("Delete book…", self.delete_selected)
        self.library.currentItemChanged.connect(
            lambda item: self.delete.setVisible(item is not None)
        )
        self.delete.hide()
        rail.addWidget(self.delete)
        self.theme = button("Dark theme", self.toggle_theme)
        rail.addWidget(self.theme)
        rail.addWidget(button("Settings", self.setup))
        self.mode_file = shelf.config / "dark"
        self.dark = self.mode_file.exists() and self.mode_file.read_bytes() == b"1"
        self.style_app()
        workspace, body = panel(24)
        split = row(self.side, workspace)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)
        split.setStretch(1, 1)
        container.setLayout(split)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        welcome, layout = panel()
        layout.addStretch()
        art = label("")
        illustration(art, 236)
        layout.addWidget(art)
        for caption, role in (
            ("Start a story", "heading"),
            ("Give SAGA a premise. You can edit the plan before it writes a scene.", "muted"),
        ):
            line = label(caption, role)
            line.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(line)
        layout.addSpacing(10)
        layout.addLayout(row(None, button("New story", self.create_story, "primary"), None))
        layout.addStretch()
        self.pages.addWidget(welcome)
        main, layout = panel()
        self.title = BookTitle()
        self.meta = label("", "muted")
        self.ask_button = button("Ask", self.ask_book)
        self.branch_button = button("Branch…", self.branch)
        self.export = button("Export…", self.save_export, "primary")
        self.folder = button("Show files", self.reveal)
        header = row(self.title, self.ask_button, self.folder, self.branch_button, self.export)
        header.setStretch(0, 1)
        layout.addLayout(header)
        layout.addWidget(self.meta)
        self.dismissed: set[str] = set()
        self.notice = QWidget()
        self.notice_text = label("")
        self.dismiss = button("Dismiss", self.dismiss_notice)
        notice = row(self.notice_text, button("Review repairs", self.repair_memory), self.dismiss)
        notice.setContentsMargins(0, 0, 0, 0)
        notice.setStretch(0, 1)
        self.notice.setLayout(notice)
        layout.addWidget(self.notice)
        self.reader = Reader()
        self.reader.repair.connect(self.repair_memory)
        self.reader.query.connect(self.lookup)
        self.reader.selection.connect(self.actions_for_book)
        layout.addWidget(self.reader, 1)
        self.edit = button("Edit plan", self.edit_plan)
        self.revise = button("Revise scene", self.change)
        self.accept = button("Accept chapter", self.keep, "primary")
        self.automatic = button("Write remaining", self.generate)
        self.advance = button("Approve and draft", self.preview, "primary")
        self.resume = button("Resume", self.preview)
        self.hint = label("", "muted")
        actions = row(
            self.hint,
            self.edit,
            self.resume,
            self.revise,
            self.accept,
            self.automatic,
            self.advance,
        )
        actions.setStretch(0, 1)
        layout.addLayout(actions)
        self.pages.addWidget(main)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        body.addWidget(self.progress)
        self.status = label("", "message")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.stop = button("Stop", self.stop_work)
        self.stop.hide()
        footer = row(self.status, self.stop)
        footer.setStretch(0, 1)
        body.addLayout(footer)
        self.activity.changed.connect(self.busy)
        self.activity.progress.connect(self.status.setText)
        self.activity.failed.connect(self.failed)
        self.refresh_library()

    def style_app(self) -> None:
        app = QApplication.instance()
        assert isinstance(app, QApplication)
        apply_theme(app, self.dark)
        self.theme.setText("Light theme" if self.dark else "Dark theme")

    def toggle_theme(self) -> None:
        self.dark = not self.dark
        self.style_app()
        self.shelf.config.mkdir(mode=0o700, parents=True, exist_ok=True)
        replace_private(self.mode_file, b"1" if self.dark else b"0")

    def setup(self) -> bool:
        try:
            wizard = Setup(self.shelf, self)
        except (OSError, ValueError) as error:
            self.status.setText(problem(error))
            return False
        accepted = wizard.exec() == QDialog.DialogCode.Accepted
        if accepted:
            settings = self.shelf.defaults()
            assert settings
            memory = f" · {settings.dimensions} embedding dimensions" if settings.dimensions else ""
            self.status.setText(f"Connected to {settings.model}{memory}")
        wizard.deleteLater()
        return accepted

    def refresh_library(self, selected: Path | None = None) -> None:
        folders = [
            p.parent
            for p in self.shelf.books.glob("*/book.json")
            if not p.parent.match(".*.repair")
        ]
        if selected and selected not in folders and has_plan(selected):
            folders.append(selected)
        self.library.clear()
        for path in sorted(folders, key=lambda p: p.name):
            try:
                title = decode(Proposal, ContentManager(path).read("book.json")).outline.title
            except (OSError, ValueError):
                title = f"Check book · {path.name[:10]}"
            if (path / "repair.json").is_file():
                title = "Repaired · " + title
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            try:
                item.setData(SHELVED, shelved(path))
            except OSError:
                pass
            item.setToolTip(str(path))
            self.library.addItem(item)
            if path == selected:
                self.library.setCurrentItem(item)
        self.library.sortItems()

    def choose_book(self, item: QListWidgetItem) -> None:
        self.open_book(Path(item.data(Qt.ItemDataRole.UserRole)))

    def open_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Open a SAGA book")
        if selected:
            self.open_book(Path(selected))

    def open_book(self, path: Path) -> None:
        try:
            story = snapshot(path)
            self.reader.load(story)
        except (ValueError, OSError, sqlite3.Error) as error:
            self.status.setText(problem(error))
            return
        self.refresh_library(path)
        self.pages.setCurrentIndex(1)
        self.title.display(story.plan.outline.title)
        report = story.repair
        self.notice.setVisible(
            bool(report and report.affected and report.source not in self.dismissed)
        )
        if report:
            self.notice_text.setText(
                f"Story memory update available  ·  Affected chapters  {len(report.affected)} / {report.chapters}"
            )
        self.meta.setText(
            f"{len(story.history)} of {len(story.plan.outline.chapters)} chapters accepted     ·     {story.words:,} / {story.plan.target_words:,} {story.plan.length_unit}     ·     {story.plan.quality.capitalize()} review"
        )
        self.status.clear()
        self.actions_for_book()

    def dismiss_notice(self) -> None:
        story = self.reader.story
        assert story and story.repair
        self.dismissed.add(story.repair.source)
        self.notice.hide()

    def repair_memory(self) -> None:
        story = self.reader.story
        assert story and story.project and story.repair
        report = story.repair
        try:
            profile = self.shelf.bound(story.files.root, story.project.services)
        except (ValueError, OSError) as error:
            profile = None
            report = replace(report, blocked=report.blocked or problem(error))
        dialog = RepairDialog(self.shelf, report, profile, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            dialog.deleteLater()
            return
        process = dialog.operation(story.files, self.server)
        dialog.deleteLater()
        expected = story.repair.source

        def ready(copy: Path) -> None:
            self.dismissed.add(expected)
            self.open_book(copy)
            if self.reader.story and self.reader.story.files.root == copy:
                self.status.setText("Opened the repaired copy. The original book is unchanged.")

        self.activity.start(process, ready)

    def delete_selected(self) -> None:
        item = self.library.currentItem()
        if not item:
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        expected = item.data(SHELVED)
        try:
            current = shelved(path)
        except OSError:
            current = None
        if expected is None or expected.plan is None or current != expected:
            story = self.reader.story
            if story and story.files.root == path:
                self.reader.story = story = None
                self.pages.setCurrentIndex(0)
            self.refresh_library(story.files.root if story else None)
            self.library.setCurrentRow(-1)
            self.status.setText("That book changed since the library was shown. Select it again.")
            return
        repairs = unfinished_repairs(path, self.shelf)
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Delete book?")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"Move “{item.text()}” to the Trash?")
        details = (
            f"This moves everything in this folder:\n{path}\n\n"
            "The book’s private graph and saved connection settings go with it. Branches, "
            "repaired copies and external databases stay as they are."
        )
        box = None
        if repairs:
            if len(repairs) == 1:
                summary = "an unfinished memory repair"
                choice = "Also move the unfinished memory repair to the Trash"
            else:
                summary = f"{len(repairs)} unfinished memory repairs"
                choice = f"Also move all unfinished memory repairs ({len(repairs)}) to the Trash"
            details += (
                f"\n\nThis book has {summary}. Leave the box unchecked to keep the "
                "repair files for another copy of this book."
            )
            box = QCheckBox(choice, dialog)
            dialog.setCheckBox(box)
        dialog.setInformativeText(details)
        confirm = dialog.addButton("Move to Trash", QMessageBox.ButtonRole.DestructiveRole)
        dialog.setDefaultButton(dialog.addButton(QMessageBox.StandardButton.Cancel))
        dialog.exec()
        confirmed = dialog.clickedButton() is confirm
        chosen = tuple(repairs) if box and box.isChecked() else ()
        dialog.deleteLater()
        if not confirmed:
            return
        title = item.text()

        async def process(progress: Progress) -> list[str]:
            progress(f"Moving “{title}” to the Trash…")
            return delete_book(path, self.shelf, self.server, expected, chosen)

        def done(notes: list[str]) -> None:
            story = self.reader.story
            if story and story.files.root == path:
                self.reader.story = story = None
                self.pages.setCurrentIndex(0)
            self.refresh_library(story.files.root if story else None)
            self.status.setText(" ".join([f"Moved “{title}” to the Trash.", *notes]))

        self.activity.start(process, done)

    def reveal(self) -> None:
        story = self.reader.story
        assert story
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(story.files.root))):
            self.status.setText(str(story.files.root))

    def actions_for_book(self) -> None:
        story = self.reader.story
        if not story:
            return
        held = story.held
        self.folder.setVisible(True)
        self.branch_button.setVisible(bool(story.history))
        self.export.setVisible(story.complete)
        self.edit.setVisible(not story.project)
        self.ask_button.setVisible(bool(story.history))
        self.automatic.setVisible(
            bool(story.project and not held and not story.complete and not story.pending)
        )
        self.advance.setVisible(not held and not story.complete)
        self.advance.setText(
            "Approve and draft"
            if not story.project
            else "Resume"
            if story.pending
            else "Draft next chapter"
        )
        self.revise.setVisible(bool(held))
        self.accept.setVisible(bool(held))
        self.resume.hide()
        if held:
            plan = story.plan
            assert isinstance(plan, Book)
            reading = (
                self.reader.tabs.currentIndex() in (1, 2)
                and self.reader.chapter.currentIndex() == held.number - 1
            )
            allowed = held.review.can_accept(plan, held.number, held.scenes, True)
            self.revise.setEnabled(reading)
            self.accept.setEnabled(reading and allowed)
            if not reading:
                message = f"Select the draft of chapter {held.number} to revise or accept it."
            elif not allowed:
                message = "Resolve the required changes in Review before acceptance."
            elif held.review.blocked(plan):
                message = "Check the flagged passages before deciding."
            else:
                message = "Read the draft and review before accepting."
        elif not story.project:
            message = "Approval locks the plan. The next chapter will pause for review."
        elif story.pending:
            message = "Finish saving the approved chapter. No new scenes will be written."
        elif story.complete:
            message = "All chapters accepted. Export the finished manuscript as Markdown."
        else:
            message = "Progress saved. Continue when you’re ready."
        self.hint.setText(message)

    def create_story(self) -> None:
        try:
            settings = self.shelf.defaults()
        except (OSError, ValueError) as error:
            self.status.setText(problem(error))
            return
        if settings is None:
            if not self.setup():
                return
            settings = self.shelf.defaults()
        assert settings
        dialog = self.idea or NewStory(self)
        dialog.use_writer(settings)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            dialog.deleteLater()
            self.idea = None
            return
        self.idea = dialog
        request = dialog.value()
        files = ContentManager(self.shelf.new_path())

        async def create(progress: Progress) -> Path:
            progress(f"Planning your story with {settings.model}…")
            async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
                await propose(files, request, Model(settings, client))
            return files.root

        def ready(path: Path) -> None:
            self.planning = False
            dialog.deleteLater()
            self.idea = None
            self.open_book(path)

        self.planning = True
        self.activity.start(create, ready)

    def edit_plan(self) -> None:
        story = self.reader.story
        assert story

        def save(book: Book) -> None:
            save_plan(story.files, story.plan, book)

        try:
            past = history(story.files, story.plan).past
            dialog = PlanEditor(
                story.plan,
                self,
                opening=story.opening,
                save=save,
                previous=past[::-1],
                settings=self.shelf.defaults(),
            )
        except (ValueError, OSError) as error:
            self.status.setText(problem(error))
            return
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.open_book(story.files.root)
        dialog.deleteLater()

    def run(self, action: Action, note: Replacement | Revision | None = None) -> None:
        story = self.reader.story
        assert story
        if (
            not story.project
            and not (self.shelf.config / "settings.json").exists()
            and not self.setup()
        ):
            return

        async def process(progress: Progress) -> Path:
            await work_on(story, self.shelf, self.server, progress, action, note)
            return story.files.root

        self.activity.start(process, self.open_book)

    def preview(self) -> None:
        self.run("preview")

    def generate(self) -> None:
        if (
            QMessageBox.question(
                self,
                "Write remaining chapters?",
                "SAGA will accept chapters automatically as they pass review. It pauses if a decision is required. Continue?",
                defaultButton=QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.run("generate")

    def keep(self) -> None:
        story = self.reader.story
        assert story and story.held and story.project
        if story.held.review.blocked(story.project.book):
            if (
                QMessageBox.question(
                    self,
                    "Keep this draft?",
                    "The reviewer raised concerns. Accept the exact text and keep the findings in the record?",
                    defaultButton=QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        self.run("accept")

    def change(self) -> None:
        story = self.reader.story
        assert story and story.held
        dialog = EditScene(story.held.scenes, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.run("revise", dialog.value())
        dialog.deleteLater()

    def ask_book(self) -> None:
        story = self.reader.story
        assert story and story.project
        try:
            settings = self.shelf.bound(story.files.root, story.project.services).services
        except (ValueError, OSError) as error:
            self.status.setText(problem(error))
            return
        dialog = Chat(self, settings, files=story.files)
        dialog.exec()
        dialog.deleteLater()

    def lookup(self, query: str) -> None:
        story = self.reader.story
        assert story and story.project
        binding = story.project.services

        async def process(progress: Progress) -> list[Passage]:
            progress("Searching accepted chapters…")
            return await search(
                story.files, query, lambda: self.shelf.bound(story.files.root, binding).services
            )

        self.activity.start(process, lambda hits: self.reader.hits.setHtml(render_hits(hits)))

    def branch(self) -> None:
        story = self.reader.story
        assert story
        maximum = min(119, len(story.history))
        after, ok = QInputDialog.getInt(
            self, "Branch this story", "Keep the opening through chapter", maximum, 1, maximum
        )
        if ok:
            path = self.shelf.new_path()
            try:
                story.branch(path, after)
                self.open_book(path)
                self.edit_plan()
            except (ValueError, OSError, sqlite3.Error) as error:
                self.status.setText(problem(error))

    def save_export(self) -> None:
        story = self.reader.story
        assert story
        directory = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        title = story.plan.outline.title.replace("/", " ").strip(". ")[:70] or "Manuscript"
        dialog = QFileDialog(self, "Export a copy", directory, "Markdown (*.md)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setOption(QFileDialog.Option.DontConfirmOverwrite)
        dialog.setDefaultSuffix("md")
        dialog.selectFile(title + ".md")
        result = dialog.exec()
        selected = dialog.selectedFiles()
        dialog.deleteLater()
        if result != QDialog.DialogCode.Accepted:
            return
        try:
            path = story.export(Path(selected[0]))
            self.status.setText(f"Saved to {path}")
        except FileExistsError:
            self.status.setText("That file already has different content. Choose a new name.")
        except (ValueError, OSError, sqlite3.Error) as error:
            self.status.setText(problem(error))

    def busy(self, working: bool) -> None:
        self.pages.setDisabled(working)
        self.side.setDisabled(working)
        self.stop.setVisible(working)
        self.stop.setEnabled(working)
        self.progress.setVisible(working)
        self.status.setText("Working…" if working else "")

    def stop_work(self) -> None:
        self.stop.setEnabled(False)
        self.activity.cancel()
        self.status.setText("Stopping at a saved step…")

    def failed(self, message: str) -> None:
        if self.planning:
            self.planning = False
            self.status.setText(message + " Open New story to retry your premise.")
            return
        if self.reader.story:
            self.open_book(self.reader.story.files.root)
            if self.reader.story.held:
                self.resume.show()
        self.status.setText(message)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.activity.busy:
            self.status.setText("Please stop the current operation before closing.")
            event.ignore()
            return
        event.accept()
