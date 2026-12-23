import os
import socket
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from saga.config.settings import Services
from saga.content import ContentManager
from saga.desktop.profiles import Shelf
from saga.story import Book, Project, SceneChapter

from .conftest import create_book
from .examples import FIRST, SECOND, Responses, StoryGraph
from .test_scenes import MEMORY, MISS, OPENING


async def test_desktop_snapshot_keeps_draft_separate_from_accepted_text(
    tmp_path: Path, project: Project, planned_book: Book
) -> None:
    from saga.desktop.books import snapshot

    files = create_book(tmp_path, project.model_copy(update={"book": planned_book}))
    graph = StoryGraph()
    empty = snapshot(files.root)
    assert empty.project and not empty.held and not empty.chapters
    await Responses(OPENING, SECOND, MISS).write(files, graph, command="preview")
    state = snapshot(files.root)
    assert not state.chapters and state.words == 0 and state.held
    assert state.held.scenes == [OPENING, SECOND]
    assert state.held.review.coverage == [1, 0, 1, 2]
    assert state.held.review.blocked(planned_book)
    assert state.expected != empty.expected
    await Responses(MEMORY).write(files, graph, command="accept")
    accepted = snapshot(files.root)
    assert not accepted.held and accepted.expected != state.expected
    assert len(accepted.chapters) == 1 and accepted.chapters[0].scenes == [OPENING, SECOND]
    assert FIRST in accepted.chapters[0].scenes[0] and not accepted.complete


@pytest.fixture(scope="session")
def application() -> Iterator[object]:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_plan_form_updates_two_chapters_without_losing_cast_or_other_scenes(
    application: object, planned_book: Book
) -> None:
    from saga.desktop.editors import PlanEditor

    editor = PlanEditor(planned_book)
    editor.title.setText("Both banks")
    editor.scenes[0].action.setPlainText("Ada pays Ben.")
    editor.chapter.setCurrentIndex(1)
    editor.scenes[1].turn.setPlainText("Ben walks up the steps.")
    revised = editor.value()
    assert revised.outline.title == "Both banks"
    assert revised.outline.entities == planned_book.outline.entities
    first, second = revised.outline.chapters
    assert isinstance(first, SceneChapter) and isinstance(second, SceneChapter)
    assert first.scenes[0].action == "Ada pays Ben."
    assert second.scenes[1].turn == "Ben walks up the steps."
    assert second.scenes[0].action == "Ada releases the rope."
    assert planned_book.outline.title == "The Fare"
    editor.close()


def test_new_story_has_sensible_first_book_defaults(application: object) -> None:
    from saga.desktop.editors import NewStory

    dialog = NewStory()
    dialog.premise.setPlainText("A train vanishes.")
    dialog.voice.setText("First person")
    request = dialog.value()
    assert "A train vanishes." in request.premise and "First person" in request.premise
    assert request.chapters == 2 and request.scenes == 2 and request.words == 1600
    assert not request.strict and request.revisions == 1
    dialog.close()


def test_exact_scene_edit_preserves_the_selected_draft_and_other_scene(application: object) -> None:
    from saga.desktop.editors import EditScene
    from saga.draft import Replacement, Revision

    dialog = EditScene([FIRST, SECOND])
    dialog.scene.setCurrentIndex(1)
    dialog.mode.setCurrentIndex(1)
    dialog.direction.setPlainText("End sooner")
    instruction = dialog.value()
    assert isinstance(instruction, Revision)
    assert instruction.scene == 2 and instruction.redraft and instruction.repair == "End sooner"
    dialog.mode.setCurrentIndex(2)
    dialog.text.setPlainText("A light.")
    exact = dialog.value()
    assert isinstance(exact, Replacement)
    assert exact.scene == 2 and exact.old == SECOND and exact.apply(SECOND) == "A light."
    dialog.close()


def test_setup_presets_isolate_provider_keys_and_never_save_on_cancel(
    application: object, tmp_path: Path
) -> None:
    from saga.desktop.profiles import Shelf
    from saga.desktop.setup import Setup

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    setup = Setup(shelf)
    assert setup.writer.url.text() == "http://127.0.0.1:11434/v1"
    setup.writer.key.setText("private")
    setup.provider.setCurrentText("LM Studio")
    assert setup.writer.url.text() == "http://127.0.0.1:1234/v1" and not setup.writer.key.text()
    setup.provider.setCurrentText("llama.cpp")
    assert setup.writer.url.text() == "http://127.0.0.1:8080/v1"
    setup.writer.models.setCurrentText("creative")
    assert setup.settings().model == "creative" and setup.settings().neo4j_uri is None
    setup.reject()
    assert shelf.defaults() is None


def test_setup_can_adopt_new_limits_without_replacing_saved_preferences(
    application: object, tmp_path: Path
) -> None:
    from saga.config.settings import Services
    from saga.desktop.profiles import Shelf
    from saga.desktop.setup import Setup

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    previous = Services(
        model="writer",
        max_tokens=8192,
        timeout_seconds=300,
        max_request_bytes=90_000,
        prose_temperature=0.7,
    )
    shelf.save(previous)
    setup = Setup(shelf)
    setup.advanced.setChecked(True)
    assert setup.settings() == previous
    setup.reset_limits.click()
    updated = setup.settings()
    assert updated == previous.model_copy(update={"max_tokens": 65_536, "timeout_seconds": 0})
    assert setup.timeout.text() == "No limit"
    assert shelf.defaults() == previous
    setup.finish(updated)
    reopened = Setup(shelf)
    assert reopened.settings() == updated
    reopened.timeout.setValue(600)
    assert reopened.settings().timeout_seconds == 600
    reopened.reject()
    assert shelf.defaults() == updated


def test_writer_errors_distinguish_connection_and_generation_limits() -> None:
    import httpx

    from saga.desktop.widgets import problem

    connection = problem(httpx.ConnectTimeout("private"))
    assert "connection" in connection.lower() and "Settings" not in connection
    assert "0" in problem(TimeoutError())
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    response = httpx.Response(400, request=request, text="private")
    rejected = problem(httpx.HTTPStatusError("private", request=request, response=response))
    assert "400" in rejected and "output limit" in rejected.lower()
    assert "private" not in connection + rejected


def test_desktop_worker_runs_outside_gui_and_delivers_to_main_thread(application: object) -> None:
    import threading
    from collections.abc import Callable

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QWidget

    from saga.desktop.jobs import Activity

    window = QWidget()
    job = Activity(window)
    main = threading.get_ident()
    results: list[int] = []
    loop = QEventLoop()

    async def process(progress: Callable[[str], None]) -> int:
        progress("Working")
        return threading.get_ident()

    def complete(value: int) -> None:
        results.extend([value, threading.get_ident()])
        loop.quit()

    QTimer.singleShot(5000, loop.quit)
    job.start(process, complete)
    assert job.busy
    loop.exec()
    assert len(results) == 2 and results[0] != main and results[1] == main
    assert not job.busy
    window.close()


def test_review_page_escapes_prose_and_keeps_missed_events_visible(
    application: object, tmp_path: Path, project: Project, planned_book: Book
) -> None:
    from saga.content import ContentManager
    from saga.desktop.books import ChapterText, Story
    from saga.desktop.reader import Reader, render_hits
    from saga.memory import Passage
    from saga.story import Assessment, Finding

    manuscript = "Ada walks. <img src='some-file'>\n\nShe waves."
    issue = Finding(scene=1, repair="Restore <the coin>.", blocking=True)
    draft = ChapterText(
        1,
        [manuscript, SECOND],
        Assessment(issues=[issue], coverage=[0, 2, 1, 2], transitions=[True]),
        [],
        [],
    )
    story = Story(
        ContentManager(tmp_path),
        planned_book,
        project=project.model_copy(update={"book": planned_book}),
        held=draft,
    )
    view = Reader()
    view.load(story)
    assert "<img src='some-file'>" in view.manuscript.toPlainText()
    assert "Restore <the coin>." in view.review.toPlainText()
    assert "Ben offers Ada a coin." in view.review.toPlainText()
    assert "She waves." in view.review.toPlainText()
    assert not view.search.isEnabled()
    assert "&lt;img" in render_hits([Passage(1, 1, 1, manuscript)])
    view.close()


def test_window_reopens_book_and_shows_approval_only_for_new_plans(
    application: object, tmp_path: Path, planned_book: Book
) -> None:
    from saga.content import ContentManager
    from saga.desktop.profiles import Shelf
    from saga.desktop.window import Window

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    files = ContentManager(shelf.new_path())
    files.create()
    files.write("book.json", planned_book.model_dump_json().encode())
    window = Window(shelf)
    window.show()
    assert window.library.count() == 1
    window.open_book(files.root)
    assert window.reader.story and window.reader.story.plan.outline.title == "The Fare"
    assert window.edit.isVisible() and window.advance.isVisible()
    assert window.advance.text() == "Approve and draft"
    assert not window.accept.isVisible()
    assert not window.export.isVisible()
    window.close()


def test_scene_edits_survive_switching_mode_and_scene(application: object) -> None:
    from saga.desktop.editors import EditScene

    dialog = EditScene([FIRST, SECOND])
    dialog.mode.setCurrentIndex(2)
    dialog.text.setPlainText("Different opening.")
    dialog.scene.setCurrentIndex(1)
    assert dialog.text.toPlainText() == SECOND.replace("\r\n", "\n")
    dialog.mode.setCurrentIndex(0)
    dialog.scene.setCurrentIndex(0)
    assert dialog.text.toPlainText() == FIRST
    dialog.mode.setCurrentIndex(2)
    assert dialog.text.toPlainText() == "Different opening."
    dialog.close()


@pytest.mark.parametrize(
    "platform, variable, expected",
    [
        ("linux", None, False),
        ("linux", "DISPLAY", True),
        ("linux", "WAYLAND_DISPLAY", True),
        ("linux", "QT_QPA_PLATFORM", True),
        ("darwin", None, True),
    ],
)
def test_display_check_only_needs_the_environment_off_macos(
    monkeypatch: pytest.MonkeyPatch, platform: str, variable: str | None, expected: bool
) -> None:
    from saga.desktop import has_display

    for key in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
        monkeypatch.delenv(key, raising=False)
    if variable:
        monkeypatch.setenv(variable, "test")
    monkeypatch.setattr(sys, "platform", platform)
    assert has_display() is expected


def test_desktop_command_has_offline_help_and_checks_display() -> None:
    from .test_cli import invoke

    result = invoke("desktop", "--help")
    assert result.returncode == 0 and "desktop" in result.stdout
    if sys.platform == "darwin":
        return  # The app would open: macOS has no display variable to check.
    unavailable = invoke("desktop")
    assert unavailable.returncode == 1 and "graphical session" in unavailable.stderr


def test_worker_recovers_after_immediate_cancellation(application: object) -> None:
    import asyncio
    from collections.abc import Callable

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QWidget

    from saga.desktop.jobs import Activity

    view = QWidget()
    activity = Activity(view)
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(loop.quit)
    timer.start(5000)
    stopped: list[str] = []
    finished: list[int] = []

    def failed(message: str) -> None:
        stopped.append(message)
        loop.quit()

    def done(number: int) -> None:
        finished.append(number)
        loop.quit()

    activity.failed.connect(failed)

    async def slow(progress: Callable[[str], None]) -> int:
        await asyncio.sleep(10)
        return -1

    async def fast(progress: Callable[[str], None]) -> int:
        return 5

    for _ in range(10):
        activity.start(slow, done)
        activity.cancel()
        loop.exec()
        assert not activity.busy
        activity.start(fast, done)
        loop.exec()
        assert not activity.busy

    assert finished == [5] * 10
    assert len(stopped) == 10 and all("Stopped." in message for message in stopped)
    view.close()


async def test_export_copy_is_exact_and_preserves_other_files(
    files: ContentManager, tmp_path: Path
) -> None:
    from saga.desktop.books import snapshot

    from .examples import PLAN, REVIEW

    graph = StoryGraph()
    await Responses(PLAN, FIRST, SECOND, REVIEW).write(files, graph)
    story = snapshot(files.root)
    target = tmp_path / "My story.md"
    with pytest.raises(ValueError, match="Finish"):
        story.export(target)
    assert not target.exists()
    await Responses(PLAN, "Ben and Ada row.", "Dawn.", REVIEW).write(files, graph)
    story = snapshot(files.root)
    assert story.export(target) == target
    assert target.read_bytes() == story.export().read_bytes()
    assert target.stat().st_mode & 0o777 == 0o600
    target.write_bytes(b"Author's separate edits")
    with pytest.raises(FileExistsError):
        story.export(target)
    assert target.read_bytes() == b"Author's separate edits"


def test_failed_planning_keeps_the_premise_for_retry(application: object, tmp_path: Path) -> None:
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from saga.config.settings import Services
    from saga.desktop.editors import NewStory
    from saga.desktop.profiles import Shelf
    from saga.desktop.window import Window

    shelf = Shelf(tmp_path / "data", tmp_path / "options")
    shelf.save(Services(model="writer", max_request_bytes=1))
    window = Window(shelf)
    window.show()
    seen: list[str] = []
    loop = QEventLoop()
    window.activity.failed.connect(loop.quit)

    def enter() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, NewStory)
        seen.append(dialog.premise.toPlainText())
        if len(seen) == 1:
            dialog.premise.setPlainText("The lost notebook.")
            dialog.accept()
        else:
            dialog.reject()

    QTimer.singleShot(0, enter)
    window.create_story()
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    assert not window.activity.busy and not shelf.books.exists()
    QTimer.singleShot(0, enter)
    window.create_story()
    window.close()
    assert seen == ["", "The lost notebook."]


def test_long_title_fits_and_has_the_full_accessible_name(application: object) -> None:
    from saga.desktop.widgets import BookTitle

    view = BookTitle()
    name = "The Clockwork Tower and Its Many Hidden Rooms"
    view.resize(185, 50)
    view.display(name)
    view.show()
    assert view.text().endswith("…") and view.accessibleName() == name
    view.resize(1400, 50)
    assert view.text() == name
    view.close()


def test_inspiration_and_rename_are_reversible_across_chapters(
    application: object, planned_book: Book
) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialog

    from saga.desktop.editors import PlanEditor

    editor = PlanEditor(planned_book)
    editor.tabs.setCurrentIndex(1)
    editor.cast.setCurrentCell(0, 0)
    editor.suggest()
    tool = editor.inspiration
    old = tool.name.text()
    tool.generate()
    assert tool.name.text() != old

    def confirm() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QDialog)
        dialog.accept()

    QTimer.singleShot(0, confirm)
    tool.use()
    revised = editor.value()
    assert revised.outline.viewpoints[0] == tool.name.text()
    assert all("Ada" not in chapter.beat for chapter in revised.outline.chapters)
    editor.edits.back()
    assert editor.value() == planned_book
    editor.edits.forward()
    assert editor.value() == revised
    editor.append_chapter()
    editor.edits.back()
    assert editor.value() == revised
    editor.new_entry()
    editor.insert_name("Sally")
    editor.edits.back()
    assert editor.form_data()["outline"]["entities"][-1]["name"] == ""
    editor.edits.back()
    assert editor.value() == revised
    editor.close()


def test_floating_chat_needs_review_and_preserves_newer_user_edits(application: object) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialog

    from saga.assistant import Exchange, Response
    from saga.config.settings import Services
    from saga.desktop.editors import NewStory
    from saga.editing import Change

    settings = Services(model="writer")
    editor = NewStory(settings=settings)
    editor.show()
    editor.brainstorm(settings, editor.edits)
    chat = editor.chat
    assert chat and chat.isVisible()
    chat.original = editor.form_data()
    chat.receive(
        Response(
            Exchange(question="An idea?", answer="Try this."),
            [Change(("premise",), "", "A ferry.")],
            [],
        )
    )
    assert not editor.premise.toPlainText()

    def confirm() -> None:
        review = QApplication.activeModalWidget()
        assert isinstance(review, QDialog)
        review.accept()

    editor.premise.setPlainText("My own idea.")
    QTimer.singleShot(0, confirm)
    chat.apply()
    assert editor.premise.toPlainText() == "My own idea."
    editor.edits.back()
    QTimer.singleShot(0, confirm)
    chat.apply()
    assert editor.premise.toPlainText() == "A ferry."
    editor.edits.back()
    assert editor.premise.toPlainText() == ""
    editor.reject()
    assert not chat.isVisible()


def test_retry_changes_writer_without_sharing_the_old_conversation(application: object) -> None:
    from saga.config.settings import Services
    from saga.desktop.editors import NewStory

    first = Services(model="first")
    second = Services(model="second")
    editor = NewStory(settings=first)
    editor.premise.setPlainText("Here is my idea.")
    editor.brainstorm(first, editor.edits)
    assert editor.chat and editor.chat.settings == first
    editor.reject()
    editor.use_writer(second)
    assert editor.chat is None and editor.settings == second
    assert editor.value().premise == "Here is my idea."


def test_setup_shows_saved_embedding_protocol(application: object, tmp_path: Path) -> None:
    from saga.config.settings import Services
    from saga.desktop.profiles import Shelf
    from saga.desktop.setup import Setup

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    shelf.save(
        Services(
            model="writer",
            embedding_url="http://proxy/v1",
            embedding_model="example",
            embedding_protocol="ollama",
            dimensions=2,
        )
    )
    setup = Setup(shelf)
    assert setup.semantic.isChecked()
    assert setup.embedding.protocol.currentText() == "Ollama"
    setup.reject()


def test_character_target_can_be_selected_and_undone(
    application: object, planned_book: Book
) -> None:
    from saga.desktop.editors import NewStory, PlanEditor

    story = NewStory()
    story.premise.setPlainText("日本語で書いてください。")
    story.units.setCurrentText("Characters")
    assert story.value().length_unit == "characters"
    story.close()
    editor = PlanEditor(planned_book)
    editor.units.setCurrentText("Characters")
    assert editor.value().length_unit == "characters"
    editor.edits.back()
    assert editor.value() == planned_book
    editor.edits.forward()
    assert editor.value().length_unit == "characters"
    editor.close()


def test_repair_force_keeps_safety_checks_and_finds_interrupted_copy(
    application: object, tmp_path: Path
) -> None:
    from dataclasses import replace

    from saga.config.settings import Services
    from saga.desktop.profiles import Profile, Shelf
    from saga.desktop.repair import RepairDialog
    from saga.repair import RepairReport, staging

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    profile = Profile(services=Services(model="writer", neo4j_uri="bolt://localhost:7687"))
    report = RepairReport(3, 6, 0, (), "", "a" * 64)
    dialog = RepairDialog(shelf, report, profile)
    assert dialog.full.isChecked() and not dialog.force.isChecked()
    assert not dialog.start.isEnabled()
    dialog.force.click()
    assert dialog.start.isEnabled() and "3 chapters" in dialog.summary.text()
    assert profile.services.text_url in dialog.details.text()
    first = dialog.path
    dialog.quick.click()
    assert dialog.path != first and profile.services.text_url not in dialog.details.text()
    resume = dialog.path
    dialog.reject()
    assert not shelf.books.exists()
    staging(resume).mkdir(parents=True)
    again = RepairDialog(shelf, report, profile)
    assert again.path == resume and again.quick.isChecked() and again.force.isChecked()
    assert again.start.text() == "Resume repair"
    again.reject()
    staging(resume).rename(resume)
    blocked = RepairDialog(shelf, replace(report, blocked="Finish the draft."), profile)
    blocked.quick.click()
    blocked.force.click()
    assert blocked.path != resume and not blocked.start.isEnabled()
    assert blocked.details.text() == "Finish the draft."
    blocked.reject()
    conflict = RepairDialog(shelf, replace(report, affected=(2,), needs_facts=2), profile)
    conflict.force.click()
    assert conflict.full.isChecked() and not conflict.quick.isEnabled()
    assert conflict.start.isEnabled()
    conflict.reject()


def test_repair_notice_can_be_dismissed_without_losing_memory_action(
    application: object, tmp_path: Path, project: Project
) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from saga.config.settings import Services
    from saga.desktop.profiles import Shelf
    from saga.desktop.repair import RepairDialog
    from saga.desktop.window import Window
    from saga.repair import staging

    from .test_repair_cli import SOURCE, accepted_book

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    files = accepted_book(shelf.books, project, "AdaはBenと会った。")
    hidden = ContentManager(staging(shelf.new_path()))
    hidden.create()
    hidden.write("book.json", files.read("book.json"))
    window = Window(shelf)
    window.show()
    window.open_book(files.root)
    assert window.library.count() == 1 and window.notice.isVisible()
    assert window.reader.story and window.reader.story.repair
    assert window.reader.story.repair.missing == 2
    window.dismiss.click()
    window.open_book(files.root)
    assert not window.notice.isVisible()
    window.reader.tabs.setCurrentIndex(4)
    assert window.reader.repair_button.isVisible()
    choices: list[bool] = []

    def cancel() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, RepairDialog)
        choices.append(dialog.start.isEnabled() and not dialog.force.isChecked())
        dialog.reject()

    QTimer.singleShot(0, cancel)
    window.reader.repair_button.click()
    assert choices == [False] and not window.activity.busy
    shelf.save(Services(model="writer", neo4j_uri=SOURCE["SAGA_NEO4J_URI"]))
    QTimer.singleShot(0, cancel)
    window.reader.repair_button.click()
    assert choices == [False, True] and not window.activity.busy
    assert not (shelf.data / "graphs").exists()
    window.close()


def test_quick_repair_opens_a_separate_desktop_copy(
    application: object, tmp_path: Path, project: Project, pytestconfig: pytest.Config
) -> None:
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from saga.config.settings import Services
    from saga.desktop.managed import ManagedGraph
    from saga.desktop.profiles import Shelf
    from saga.desktop.repair import RepairDialog
    from saga.desktop.window import Window

    from .test_repair_cli import SOURCE, accepted_book

    runtime: Path | None = pytestconfig.getoption("--managed-runtime")
    if not runtime:
        pytest.skip("Needs --managed-runtime for a private Neo4j store")
    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    shelf.save(Services(model="writer", neo4j_uri=SOURCE["SAGA_NEO4J_URI"]))
    files = accepted_book(shelf.books, project, "AdaはBenと会った。")
    window = Window(shelf)
    window.server = ManagedGraph(shelf, runtime)
    window.open_book(files.root)
    original = files.read("chapters/001.md")
    loop = QEventLoop()

    def choose_quick() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, RepairDialog)
        dialog.quick.click()
        dialog.start.click()

    try:
        QTimer.singleShot(0, choose_quick)
        window.repair_memory()
        assert window.activity.busy
        window.activity.changed.connect(loop.quit)
        loop.exec()
        story = window.reader.story
        assert story and story.project and story.files.root != files.root, window.status.text()
        assert story.history[0].mentions == [["Ada", "Ben"], ["Ada", "Ben"]]
        assert story.files.read("chapters/001.md") == original == files.read("chapters/001.md")
        assert window.library.count() == 2
        assert window.library.currentItem().text().startswith("Repaired · ")
        assert shelf.bound(story.files.root, story.project.services).managed == window.server.active
    finally:
        window.server.close()
        window.close()


@pytest.fixture
def trash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand in for the desktop's Trash so tests never touch the real one."""
    folder = tmp_path / "trash"
    folder.mkdir()

    def move(path: Path) -> Path:
        return path.rename(folder / path.name)

    monkeypatch.setattr("saga.desktop.books.move_to_trash", move)
    return folder


def managed_book(shelf: Shelf, plan: Book) -> tuple[Path, Path, Path]:
    files = ContentManager(shelf.new_path())
    files.create()
    files.write("book.json", plan.model_dump_json().encode())
    profile = shelf.bind(files.root, Services(model="writer"))
    graph = shelf.data / "graphs" / str(profile.managed)
    graph.mkdir(parents=True)
    return files.root, graph, shelf.profile_path(files.root)


def unfinished_repair(shelf: Shelf, name: str, source: str) -> tuple[Path, Path, Path]:
    from saga.repair import RepairJob
    from saga.story import checksum

    staging = shelf.books / f".{name}.repair"
    staging.mkdir(parents=True)
    job = RepairJob(identity=name, source=source, services=checksum(b"x"), full=False, force=False)
    (staging / "repair.json").write_bytes(job.encode())
    profile = shelf.bind(shelf.books / name, Services(model="writer"))
    graph = shelf.data / "graphs" / str(profile.managed)
    graph.mkdir(parents=True)
    return staging, graph, shelf.profile_path(shelf.books / name)


def test_delete_moves_all_parts_of_only_the_chosen_book(
    tmp_path: Path, planned_book: Book, trash: Path
) -> None:
    from saga.desktop.books import delete_book, shelved
    from saga.desktop.managed import ManagedGraph

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    shelf.save(Services(model="writer"))
    parts = managed_book(shelf, planned_book)
    others = managed_book(shelf, planned_book)
    notes = delete_book(parts[0], shelf, ManagedGraph(shelf), shelved(parts[0]))
    assert not notes and not any(part.exists() for part in parts)
    assert {item.name for item in trash.iterdir()} == {part.name for part in parts}
    assert all(part.exists() for part in others) and shelf.defaults()


def test_delete_refuses_a_replaced_folder_or_a_book_in_use(
    tmp_path: Path, planned_book: Book, trash: Path
) -> None:
    import shutil

    from saga.desktop.books import delete_book, shelved
    from saga.desktop.managed import ManagedGraph
    from saga.desktop.profiles import Profile

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    parts = managed_book(shelf, planned_book)
    server = ManagedGraph(shelf)
    listed = shelved(parts[0])
    # The listed folder is replaced, even by an identical copy, before Delete is chosen.
    parts[0].rename(tmp_path / "moved away")
    shutil.copytree(tmp_path / "moved away", parts[0])
    (parts[0] / "notes.txt").write_text("unrelated")
    with pytest.raises(ValueError, match="Select it again"):
        delete_book(parts[0], shelf, server, listed)
    assert (parts[0] / "notes.txt").exists() and parts[1].exists() and parts[2].exists()
    current = shelved(parts[0])
    with ContentManager(parts[0]).lock(), pytest.raises(BlockingIOError):
        delete_book(parts[0], shelf, server, current)
    port = int(str(Profile.load(parts[2]).services.neo4j_uri).split(":")[-1])
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen()
        with pytest.raises(OSError, match="port"):
            delete_book(parts[0], shelf, server, current)
    assert all(part.exists() for part in parts) and not list(trash.iterdir())


def test_failed_delete_keeps_the_manuscript_and_never_replaces_new_files(
    tmp_path: Path, planned_book: Book, trash: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saga.desktop import books
    from saga.desktop.managed import ManagedGraph

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    parts = managed_book(shelf, planned_book)
    move = books.move_to_trash
    seen: list[Path] = []
    replacement = b'{"written": "after the move"}'

    def refuse_book(path: Path) -> Path:
        seen.append(path)
        if path == parts[0]:
            if replace_settings:
                parts[2].write_bytes(replacement)
            raise OSError("No Trash here")
        return move(path)

    monkeypatch.setattr(books, "move_to_trash", refuse_book)
    replace_settings = False
    with pytest.raises(OSError, match="No Trash") as failure:
        books.delete_book(parts[0], shelf, ManagedGraph(shelf), books.shelved(parts[0]))
    assert seen[-1] == parts[0] and "put back" not in str(failure.value)
    assert all(part.exists() for part in parts) and not list(trash.iterdir())

    replace_settings = True
    with pytest.raises(OSError, match="could not be put back") as failure:
        books.delete_book(parts[0], shelf, ManagedGraph(shelf), books.shelved(parts[0]))
    assert str(trash / parts[2].name) in str(failure.value)
    assert parts[2].read_bytes() == replacement and (trash / parts[2].name).exists()
    assert parts[1].exists() and (parts[0] / "book.json").exists()


def test_delete_moves_an_unfinished_repair_only_when_chosen(
    files: ContentManager, project: Project, tmp_path: Path, trash: Path
) -> None:
    import shutil

    from saga.desktop.books import delete_book, shelved, unfinished_repairs
    from saga.desktop.managed import ManagedGraph
    from saga.desktop.profiles import Profile
    from saga.story import checksum

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    server = ManagedGraph(shelf)
    Profile(services=Services(model="writer")).save(shelf.profile_path(files.root))
    ours = unfinished_repair(shelf, "ours", project.digest)
    theirs = unfinished_repair(shelf, "theirs", checksum(b"another book"))
    finished = shelf.books / "finished"
    finished.mkdir()
    (finished / "repair.json").write_bytes((ours[0] / "repair.json").read_bytes())
    assert unfinished_repairs(files.root, shelf) == [ours[0]]
    # A backup that no list knows about matches the same repair, so nothing moves by default.
    backup = tmp_path / "unlisted backup"
    shutil.copytree(files.root, backup)
    assert unfinished_repairs(backup, shelf) == [ours[0]]
    delete_book(backup, shelf, server, shelved(backup))
    assert not backup.exists() and all(item.exists() for item in ours)
    # Only repairs that still started from this book move, even if others are passed in.
    delete_book(files.root, shelf, server, shelved(files.root), (ours[0], theirs[0]))
    gone = [files.root, shelf.profile_path(files.root), *ours]
    assert not any(item.exists() for item in gone)
    assert all(item.exists() for item in theirs) and finished.exists()
    assert {item.name for item in trash.iterdir()} == {item.name for item in [*gone, backup]}


def test_damaged_approved_book_can_still_be_deleted(
    files: ContentManager, project: Project, tmp_path: Path, trash: Path
) -> None:
    from saga.desktop.books import delete_book, shelved
    from saga.desktop.managed import ManagedGraph
    from saga.library import database_path

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    repair = unfinished_repair(shelf, "ours", project.digest)
    graph = shelf.data / "graphs" / ("a" * 32)
    graph.mkdir()
    connection = shelf.profile_path(files.root)
    connection.write_bytes(b"{")
    database_path(files).write_bytes(b"not a database")
    notes = delete_book(files.root, shelf, ManagedGraph(shelf), shelved(files.root), (repair[0],))
    assert not files.root.exists() and not connection.exists()
    assert len(notes) == 1 and "unreadable" in notes[0] and graph.exists()
    assert all(item.exists() for item in repair)


def test_window_deletes_only_after_confirmation(
    application: object, tmp_path: Path, planned_book: Book, trash: Path
) -> None:
    from PySide6.QtCore import QEventLoop, Qt, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from saga.desktop.window import Window

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    parts = managed_book(shelf, planned_book)
    damaged = shelf.new_path()
    damaged.mkdir()
    (damaged / "book.json").write_text("{")
    window = Window(shelf)
    window.show()
    assert not window.delete.isVisible()
    prompts: list[str] = []

    def delete(choice: str) -> None:
        def answer() -> None:
            dialog = QApplication.activeModalWidget()
            assert isinstance(dialog, QMessageBox)
            prompts.append(dialog.text() + dialog.informativeText())
            next(b for b in dialog.buttons() if b.text().replace("&", "") == choice).click()

        QTimer.singleShot(0, answer)
        window.delete.click()
        if window.activity.busy:
            loop = QEventLoop()
            window.activity.changed.connect(loop.quit)
            QTimer.singleShot(5000, loop.quit)
            loop.exec()
            QApplication.processEvents()

    # A library entry whose folder was replaced asks to be selected again.
    window.library.setCurrentRow(0)
    stale = Path(window.library.item(0).data(Qt.ItemDataRole.UserRole))
    stale.rename(tmp_path / "earlier")
    stale.mkdir()
    (stale / "book.json").write_text("{")

    def refuse_any_dialog() -> None:
        if dialog := QApplication.activeModalWidget():
            prompts.append("unexpected dialog")
            dialog.close()

    QTimer.singleShot(0, refuse_any_dialog)
    window.delete.click()
    QApplication.processEvents()
    assert stale.exists() and not prompts and "Select it again" in window.status.text()

    window.open_book(parts[0])
    assert window.delete.isVisible()
    delete("Cancel")
    assert all(part.exists() for part in parts) and window.pages.currentIndex() == 1
    assert "The Fare" in prompts[0] and str(parts[0]) in prompts[0]

    # A damaged book cannot be opened, but can still be selected and deleted.
    window.library.setCurrentRow(0)
    assert "Check book" in window.library.item(0).text()
    delete("Move to Trash")
    assert not damaged.exists() and window.library.count() == 1
    assert window.reader.story and window.pages.currentIndex() == 1

    delete("Move to Trash")
    assert not any(part.exists() for part in parts)
    assert window.library.count() == 0 and window.reader.story is None
    assert window.pages.currentIndex() == 0 and not window.delete.isVisible()
    assert window.status.text() == "Moved “The Fare” to the Trash."
    window.close()


def confirm_delete(window: object, choice: str, tick: bool = False) -> list[str]:
    """Answer the delete confirmation and wait for the move; returns what the dialog showed."""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from saga.desktop.window import Window

    assert isinstance(window, Window)
    shown: list[str] = []

    def answer() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QMessageBox)
        box = dialog.checkBox()
        shown.append(dialog.informativeText())
        shown.append(box.text() if box and not box.isChecked() else "")
        if box and tick:
            box.setChecked(True)
        next(b for b in dialog.buttons() if b.text().replace("&", "") == choice).click()

    QTimer.singleShot(0, answer)
    window.delete.click()
    if window.activity.busy:
        loop = QEventLoop()
        window.activity.changed.connect(loop.quit)
        QTimer.singleShot(5000, loop.quit)
        loop.exec()
        QApplication.processEvents()
    return shown


def test_window_drops_a_stale_selection_instead_of_offering_its_replacement(
    application: object, tmp_path: Path, planned_book: Book, trash: Path
) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from saga.desktop.window import Window

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    parts = managed_book(shelf, planned_book)
    window = Window(shelf)
    window.show()
    window.open_book(parts[0])
    assert window.delete.isVisible()
    parts[0].rename(tmp_path / "moved aside")
    parts[0].mkdir()
    (parts[0] / "notes.txt").write_text("unrelated")
    surprises: list[str] = []

    def refuse_any_dialog() -> None:
        if dialog := QApplication.activeModalWidget():
            surprises.append("unexpected dialog")
            dialog.close()

    for _ in range(2):
        QTimer.singleShot(0, refuse_any_dialog)
        window.delete.click()
        QApplication.processEvents()
    assert not surprises and "Select it again" in window.status.text()
    assert window.library.count() == 0 and window.library.currentItem() is None
    assert not window.delete.isVisible() and window.reader.story is None
    assert window.pages.currentIndex() == 0
    assert (parts[0] / "notes.txt").exists() and not list(trash.iterdir())
    window.refresh_library(parts[0])
    assert window.library.count() == 0
    window.close()


@pytest.mark.parametrize(
    ("count", "summary", "label"),
    [
        (1, "an unfinished memory repair", "Also move the unfinished memory repair to the Trash"),
        (
            2,
            "2 unfinished memory repairs",
            "Also move all unfinished memory repairs (2) to the Trash",
        ),
    ],
)
def test_window_moves_unfinished_repairs_only_when_ticked(
    application: object,
    files: ContentManager,
    project: Project,
    tmp_path: Path,
    trash: Path,
    count: int,
    summary: str,
    label: str,
) -> None:
    import shutil

    from saga.desktop.window import Window

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    parts = [
        part for i in range(count) for part in unfinished_repair(shelf, f"ours-{i}", project.digest)
    ]
    backup = tmp_path / "backup"
    shutil.copytree(files.root, backup)
    window = Window(shelf)
    window.show()
    window.open_book(backup)
    shown = confirm_delete(window, "Move to Trash")
    assert summary in shown[0] and shown[1] == label
    assert not backup.exists() and all(item.exists() for item in parts)
    window.open_book(files.root)
    assert confirm_delete(window, "Move to Trash", tick=True)[1] == label
    assert not files.root.exists() and not any(item.exists() for item in parts)
    window.close()
