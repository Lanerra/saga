"""Offline reading of verified manuscripts, author decisions and their sources."""

import argparse
from difflib import unified_diff

from .content import ContentManager, decode
from .library import Library, database_path, open_library
from .memory import (
    Change,
    changes,
    chapter_names,
    current,
    focus_names,
    manuscript_context,
    relevant,
    source_passage,
)
from .story import (
    Assessment,
    Book,
    Reference,
    Review,
    SceneChapter,
    ScenePlan,
    literal_findings,
    paragraphs,
)


def report(library: Library) -> None:
    book = library.project.book
    total = len(book.outline.chapters)
    print(
        f"Accepted {len(library.accepted)}/{total} chapters · {library.words}/{book.target_words} {book.length_unit}"
    )
    for chapter in library.accepted:
        if chapter.review.issues:
            print(
                f"See review findings with status --chapter {chapter.number} and the same -p path."
            )
    if library.pending:
        print(f"Chapter {library.pending.number} is prepared. Run generate to finish publication.")
    if library.preview:
        print("Read the held chapter with status --draft. Use revise or accept.")


def show_change(library: Library, change: Change) -> None:
    fact = change.fact
    print(
        f"Chapter {change.chapter}, scene {fact.scene}, paragraph {fact.paragraph} · "
        f"{fact.kind} · {fact.subject} → {fact.target} — {fact.detail}"
    )
    print(f"  {change.passage(library.files, library.accepted)}")


def show_character(library: Library, name: str) -> None:
    outline = library.project.book.outline
    if name not in outline.names("character"):
        raise ValueError("Use an exact character name from book.json")
    actor = next(item for item in outline.entities if item.name == name)
    print(f"{name} at the opening — {actor.description}")
    planned = any(isinstance(chapter, SceneChapter) for chapter in outline.chapters)
    sections = [("History · cited manuscript passages", changes(library.accepted))]
    if not planned:
        sections.insert(
            0,
            (
                "Last recorded observations by category · later prose may supersede them",
                current(library.accepted),
            ),
        )
    for label, entries in sections:
        print(label)
        found = False
        for entry in entries:
            if name in (entry.fact.subject, entry.fact.target) or entry.fact.kind == "time":
                if planned:
                    fact = entry.fact
                    print(
                        f"Chapter {entry.chapter}, scene {fact.scene}, paragraph {fact.paragraph} · {fact.kind}"
                    )
                    print(f"  {entry.passage(library.files, library.accepted)}")
                else:
                    show_change(library, entry)
                found = True
        if not found:
            print("No cited changes.")


def explain(library: Library, number: int, references: list[Reference]) -> None:
    book = library.project.book
    focus = focus_names(book, number)
    names = chapter_names(book, number)
    print("Selected memories in retrieval order")
    if not references:
        print("Opening chapter." if number == 1 else "No recorded selection for this chapter.")
        return
    ending = library.files.text(library.accepted[number - 2].scenes[-1])[-1500:]
    planned = isinstance(book.outline.chapters[number - 1], SceneChapter)
    for source in references:
        chapter = library.accepted[source.number - 1]
        reasons = []
        if source.number == number - 1:
            reasons.append("previous ending")
        linked = sorted(
            {
                fact.scene
                for fact in chapter.review.facts
                if fact.paragraph and (fact.subject in names or fact.target in names)
            }
        )
        if linked:
            reasons.append("cited changes in scenes " + ", ".join(map(str, linked)))
        hits = [name for name in names if any(name in group for group in chapter.mentions)]
        if hits:
            reasons.append("names " + ", ".join(hits))
        if source.similarity is not None:
            reasons.append(f"Neo4j similarity {source.similarity:.4f}")
        if source.paragraph:
            reasons.append(f"semantic match at paragraph {source.paragraph}")
        print(f"Chapter {source.number}, scene {source.scene} · {' · '.join(reasons)}")
        if planned:
            continue
        print(f"Event — {chapter.review.events[source.scene - 1]}")
        print(f"Chapter context — {chapter.review.recap}")
        scene = library.files.text(chapter.scenes[source.scene - 1])
        passage = source_passage(book.outline, focus, scene)
        if passage not in ending:
            print(passage)
    if planned:
        print(manuscript_context(library.files, library.accepted[: number - 1], references, focus))
        return
    print(f"Previous chapter ending\n{ending}")
    print("Recorded changes available to the writer")
    for entry in relevant(library.accepted[: number - 1], focus):
        show_change(library, entry)


def show_review(
    book: Book, number: int, revision: int, review: Assessment, scenes: list[str], sources: bool
) -> None:
    chapter = book.outline.chapters[number - 1]
    print(f"{number}. {chapter.title} · Revisions {revision}")
    lines = [paragraphs(text) for text in scenes] if sources else []
    citations: dict[tuple[int, int], None] = {}

    def cite(scene: int, paragraph: int) -> None:
        if lines and paragraph:
            citations[scene, paragraph] = None

    if isinstance(review, Review):
        if review.summary:
            print(review.summary)
        for position, event in enumerate(review.events, start=1):
            print(f"Scene {position} — {event}")
        for fact in review.facts:
            citation = f", paragraph {fact.paragraph}" if sources and fact.paragraph else ""
            print(f"Scene {fact.scene}{citation} · {fact.subject} → {fact.target} — {fact.detail}")
            cite(fact.scene, fact.paragraph)
    if review.coverage:
        goals = chapter.goals(book.scenes_per_chapter)
        for goal, paragraph in zip(goals, review.coverage, strict=True):
            evidence = f"paragraph {paragraph}" if paragraph else "missing"
            print(f"Scene {goal.scene}, {evidence} — {goal.outcome}")
            cite(goal.scene, paragraph)
            if goal.phrases_in_order:
                print(f"  {goal.phrase_rule}")
    for index, consistent in enumerate(review.transitions, 1):
        verdict = "consistent" if consistent else "check this transition"
        print(f"Scene {index} → {index + 1} · {verdict}")
        if lines:
            print(f"  {lines[index - 1][-1]}\n  → {lines[index][0]}")
    author_decides = isinstance(chapter, SceneChapter) and book.quality == "author"
    rules = literal_findings(chapter, scenes) if author_decides else []
    for issue in review.issues:
        if issue in rules:
            label = "Exact rule"
        elif author_decides:
            label = "Reviewer concern" if issue.blocking else "Suggestion"
        else:
            label = "Required repair" if issue.blocking or book.quality == "strict" else "Review"
        citation = f", paragraph {issue.paragraph}" if issue.paragraph else ""
        print(f"{label} in scene {issue.scene}{citation} — {issue.repair}")
        cite(issue.scene, issue.paragraph)
    for scene, proof in citations:
        print(f"Scene {scene}, paragraph {proof} — {lines[scene - 1][proof - 1]}")


def show_draft(library: Library, sources: bool) -> None:
    from .draft import Draft

    if not library.preview:
        raise ValueError("No held chapter. Use generate --preview.")
    files = library.files
    draft = files.get(Draft, library.preview)
    selection = draft.sources(library)
    if not draft.plan or not draft.review:
        raise ValueError("Incomplete draft")
    book = library.project.book
    scenes = [files.text(item) for item in draft.scenes]
    review = draft.checked_review(library, files.get(ScenePlan, draft.plan), scenes)
    for position, scene in enumerate(scenes, 1):
        if sources:
            scene = "\n".join(
                f"[{index}] {line}" for index, line in enumerate(paragraphs(scene), 1)
            )
        print(f"\nScene {position}\n\n{scene}\n")
    show_review(book, draft.number, draft.revision, review, scenes, sources)
    if sources and draft.originals and draft.originals != draft.scenes:
        for index, (before, after) in enumerate(zip(draft.originals, draft.scenes, strict=True), 1):
            if before != after:
                difference = unified_diff(
                    files.text(before).splitlines(),
                    files.text(after).splitlines(),
                    f"Scene {index} before",
                    f"Scene {index} now",
                    lineterm="",
                    n=1,
                )
                print("\n".join(difference))
    if draft.originals == draft.scenes:
        print("The last revision left the text unchanged. Use revise --replace for an exact edit.")
    if not review.can_accept(book, draft.number, scenes, author_approved=True):
        print("Blocked until repaired.")
    elif review.blocked(book):
        print(
            "Automatic publication paused. As author, use revise or accept to keep the text with these findings."
        )
    else:
        print("Ready for accept or revise.")
    if sources:
        explain(library, draft.number, selection.references)


def show_chapter(library: Library, number: int, sources: bool) -> None:
    if not 1 <= number <= len(library.accepted):
        raise ValueError("Select an accepted chapter number")
    chapter = library.accepted[number - 1]
    book = library.project.book
    if chapter.author_approved and isinstance(book.outline.chapters[number - 1], SceneChapter):
        print("Accepted by the author with the following review.")
    scenes = [library.files.text(item) for item in chapter.scenes]
    show_review(book, number, chapter.revision, chapter.review, scenes, sources)
    if sources:
        explain(library, number, chapter.references)


def inspect_book(files: ContentManager, options: argparse.Namespace) -> None:
    with files.lock():
        if options.command == "export":
            with open_library(files) as library:
                report(library)
                print(f"Manuscript saved to {library.export()}")
            return
        if options.explain and not (options.draft or options.chapter is not None):
            raise ValueError("Choose --draft or --chapter with --explain")
        if not database_path(files).exists():
            book = decode(Book, files.read("book.json"))
            if options.chapter is not None or options.draft or options.character is not None:
                raise ValueError("Approve the book before inspecting its history")
            print(f"Unapproved candidate with {len(book.outline.chapters)} chapters")
            return
        with open_library(files) as library:
            if options.draft:
                show_draft(library, options.explain)
            elif options.character is not None:
                show_character(library, options.character)
            elif options.chapter is not None:
                show_chapter(library, options.chapter, options.explain)
            else:
                report(library)
                if any(chapter.mention_rule == "legacy" for chapter in library.accepted):
                    from .repair import assess

                    if assess(library).affected:
                        print(
                            "Story memory repair available. Run repair --check with the same -p path."
                        )
