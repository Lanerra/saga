"""Manuscript reading, review evidence and search across accepted chapters."""

from difflib import unified_diff
from html import escape

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWidgets import QLineEdit, QTabWidget, QTextBrowser, QVBoxLayout, QWidget

from ..memory import Passage, changes, focus_names, manuscript_context
from ..story import Book, Chapter, Proposal, Review, SceneChapter, literal_findings, paragraphs
from .books import ChapterText, Story
from .theme import SERIF
from .widgets import button, choice, panel, row


def text(value: str) -> str:
    return escape(value).replace("\n", "<br>")


def paragraph(value: str) -> str:
    return f"<p>{text(value)}</p>"


def render_plan(plan: Proposal) -> str:
    outline = plan.outline
    body = [
        "<h2>Premise</h2>",
        paragraph(plan.premise),
        "<h3>Voice and style</h3>",
        paragraph(outline.style),
        "<h3>Setting</h3>",
        paragraph(outline.setting),
    ]
    for index, chapter in enumerate(outline.chapters, 1):
        body.append(f"<h2>{index}. {text(chapter.title)}</h2>")
        if isinstance(chapter, Chapter):
            body.append(paragraph(chapter.beat))
            body.extend(paragraph(goal.outcome) for goal in chapter.requirements)
        else:
            for i, scene in enumerate(chapter.scenes, 1):
                body.append(f"<h3>Scene {i} · {text(scene.viewpoint)} at {text(scene.place)}</h3>")
                for title, description in (
                    ("Start", scene.start),
                    ("Action", scene.action),
                    ("End", scene.turn),
                ):
                    body.append(f"<p><b>{title}</b> &nbsp; {text(description)}</p>")
                if scene.phrases_in_order:
                    body.append(paragraph("In order — " + " → ".join(scene.phrases_in_order)))
        for cue, words in [
            ("Include", chapter.required_phrases),
            ("Omit", chapter.forbidden_phrases),
        ]:
            if words:
                body.append(paragraph(cue + " — " + ", ".join(words)))
    return "".join(body)


def render_hits(hits: list[Passage]) -> str:
    return "".join(
        f'<p><a href="{hit.number}/{hit.scene}/{hit.paragraph}">Chapter {hit.number} · Scene {hit.scene} · Paragraph {hit.paragraph}</a></p>'
        + paragraph(hit.text)
        for hit in hits
    ) or paragraph("No matching passages in accepted chapters.")


def render_review(story: Story, chapter: ChapterText) -> str:
    review = chapter.review
    plan = story.plan.outline.chapters[chapter.number - 1]
    lines = [paragraphs(scene) for scene in chapter.scenes]
    body = ["<h2>Review notes</h2>"]
    exact = literal_findings(plan, chapter.scenes)
    for issue in review.issues:
        kind = "Exact wording" if issue in exact else "Check" if issue.blocking else "Suggestion"
        body.append(f"<p><b>{kind} · Scene {issue.scene}</b> &nbsp; {text(issue.repair)}</p>")
        if issue.paragraph:
            body.append(
                render_hits(
                    [
                        Passage(
                            chapter.number,
                            issue.scene,
                            issue.paragraph,
                            lines[issue.scene - 1][issue.paragraph - 1],
                        )
                    ]
                )
            )
    if not review.issues:
        body.append(paragraph("No issues flagged. Check the action and ending against the text."))
    if review.coverage:
        body.append("<h2>Evidence</h2>")
        goals = plan.goals(len(lines))
        for goal, where in zip(goals, review.coverage, strict=True):
            body.append(f"<h3>Scene {goal.scene} · {text(goal.outcome)}</h3>")
            if where:
                body.append(
                    render_hits(
                        [
                            Passage(
                                chapter.number, goal.scene, where, lines[goal.scene - 1][where - 1]
                            )
                        ]
                    )
                )
            else:
                body.append("<p><b>Missing</b> · No supporting paragraph was cited.</p>")
    for index, ok in enumerate(review.transitions, 1):
        body.append(
            f"<h3>Scene {index} → {index + 1} · {'Consistent' if ok else 'Check transition'}</h3>"
        )
        body.append(paragraph(lines[index - 1][-1] + " → " + lines[index][0]))
    if chapter.originals:
        body.append("<h2>Changes since the last draft</h2>")
        if chapter.originals == chapter.scenes:
            body.append(paragraph("The text did not change. Try editing it directly."))
        for before, after in zip(chapter.originals, chapter.scenes, strict=True):
            diff = unified_diff(
                before.splitlines(), after.splitlines(), "Before", "After", lineterm="", n=1
            )
            body.append(paragraph("\n".join(diff)))
    if isinstance(review, Review):
        body.append("<h2>Indexed events</h2>")
        body.extend(paragraph(event) for event in review.events)
    if isinstance(story.plan, Book) and isinstance(plan, SceneChapter) and chapter.references:
        body.append("<h2>Passages from earlier chapters</h2>")
        body.append(
            paragraph(
                manuscript_context(
                    story.files,
                    list(story.history[: chapter.number - 1]),
                    chapter.references,
                    focus_names(story.plan, chapter.number),
                )
            )
        )
    return "".join(body)


def document() -> QTextBrowser:
    view = QTextBrowser()
    view.setOpenLinks(False)
    view.document().setDocumentMargin(21)
    view.document().setDefaultStyleSheet(
        f"p {{line-height: 140%;}} h2 {{font-family: '{SERIF}'; font-size:24px;}}"
    )
    return view


class Reader(QWidget):
    query = Signal(str)
    repair = Signal()
    selection = Signal()

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.chapter = choice([])
        self.chapter.setMinimumContentsLength(16)
        self.plan = document()
        self.manuscript = document()
        self.review = document()
        self.tabs.addTab(self.plan, "Plan")
        self.tabs.addTab(self.manuscript, "Manuscript")
        self.review_index = self.tabs.addTab(self.review, "Review")
        characters, stack = panel(0, 10)
        self.names = choice([])
        self.character = document()
        stack.addWidget(self.names)
        stack.addWidget(self.character)
        self.tabs.addTab(characters, "Characters")
        memory, stack = panel()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a phrase or ask about an earlier scene")
        self.search.returnPressed.connect(self.lookup)
        self.repair_button = button("Repair story memory…", self.repair.emit)
        stack.addLayout(row(self.search, button("Search", self.lookup), self.repair_button))
        self.hits = document()
        stack.addWidget(self.hits)
        self.tabs.addTab(memory, "Memory")
        self.tabs.setCornerWidget(self.chapter)
        layout.addWidget(self.tabs)
        self.names.currentIndexChanged.connect(self.character_page)
        self.chapter.currentIndexChanged.connect(self.show_chapter)
        self.tabs.currentChanged.connect(self.tab_changed)
        for page in (self.hits, self.review, self.character):
            page.anchorClicked.connect(self.jump)
        self.story: Story | None = None
        self.chapters: list[ChapterText] = []

    def lookup(self) -> None:
        self.query.emit(self.search.text().strip())

    def tab_changed(self) -> None:
        self.chapter.setVisible(self.tabs.currentIndex() in (1, 2))
        self.selection.emit()

    def load(self, story: Story) -> None:
        self.story = story
        self.plan.setHtml(render_plan(story.plan))
        self.chapters = story.chapters
        if story.held:
            self.chapters.append(story.held)
        self.chapter.blockSignals(True)
        self.chapter.clear()
        for item in self.chapters:
            prefix = "Draft" if item is story.held else str(item.number)
            title = story.plan.outline.chapters[item.number - 1].title
            self.chapter.addItem(f"{prefix} · {title}")
        self.chapter.setCurrentIndex(len(self.chapters) - 1)
        self.chapter.blockSignals(False)
        self.names.clear()
        self.character.clear()
        self.names.addItems(story.plan.outline.names("character"))
        self.hits.clear()
        self.search.clear()
        self.search.setEnabled(bool(story.history))
        self.tabs.setTabEnabled(4, bool(story.history))
        self.tabs.setTabEnabled(1, bool(self.chapters))
        self.tabs.setTabEnabled(2, bool(self.chapters))
        self.tabs.setCurrentIndex(1 if self.chapters else 0)
        self.tab_changed()
        self.show_chapter()

    def show_chapter(self) -> None:
        if not self.story or self.chapter.currentIndex() < 0:
            return
        current = self.chapters[self.chapter.currentIndex()]
        self.chapter.setToolTip(self.chapter.currentText())
        title = self.story.plan.outline.chapters[current.number - 1].title
        body = [
            f'<p align="center">CHAPTER {current.number}</p><h2 align="center">{text(title)}</h2>'
        ]
        for scene, prose in enumerate(current.scenes, 1):
            if scene > 1:
                body.append('<p align="center">⁕ &nbsp; ⁕ &nbsp; ⁕</p>')
            for index, line in enumerate(paragraphs(prose), 1):
                body.append(
                    f"""<p style="font-family:'{SERIF}';font-size:20px;line-height:155%"><a name="line{scene}-{index}"></a>{text(line)}</p>"""
                )
        self.manuscript.setHtml("".join(body))
        self.review.setHtml(render_review(self.story, current))
        self.tabs.setTabText(
            self.review_index,
            f"Review ({len(current.review.issues)})" if current.review.issues else "Review",
        )
        self.selection.emit()

    def jump(self, url: QUrl) -> None:
        chapter, scene, where = url.path().split("/")
        self.chapter.setCurrentIndex(int(chapter) - 1)
        self.tabs.setCurrentIndex(1)
        self.manuscript.scrollToAnchor(f"line{scene}-{where}")

    def character_page(self) -> None:
        if not self.story or self.names.currentIndex() < 0:
            return
        name = self.names.currentText()
        actor = next(entity for entity in self.story.plan.outline.entities if entity.name == name)
        body = f"<h2>{text(name)}</h2>" + paragraph(actor.description)
        hits = [
            Passage(
                item.chapter,
                item.fact.scene,
                item.fact.paragraph,
                item.passage(self.story.files, list(self.story.history)),
            )
            for item in changes(list(self.story.history))
            if name in (item.fact.subject, item.fact.target)
        ]
        if hits:
            body += "<h3>Cited passages</h3>" + render_hits(hits)
        self.character.setHtml(body)
