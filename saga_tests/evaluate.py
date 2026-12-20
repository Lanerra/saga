"""Prepare a controlled book or score its sealed prose independently of the reviewer."""

import argparse
import json
import re
from pathlib import Path

from saga.content import ContentManager, decode
from saga.library import Library, open_library
from saga.story import Book, paragraphs

STORIES = Path(__file__).parent / "stories"


def in_order(text: str, *patterns: str) -> bool:
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match is None:
            return False
        text = text[match.end() :]
    return True


def rounds(scenes: list[list[str]]) -> dict[str, bool]:
    first, bread, clock, cinema, ending = [group[0] for group in scenes]
    details = ("WREN-63", "orange", "tea chest")
    return {
        "inventory": all(word in first.lower() for word in map(str.lower, details)),
        "separate errands": all("WREN-63" not in text for text in (bread, clock, cinema)),
        "clock repair": in_order(clock, r"gear|escapement", r"bell|chime|struck|rang"),
        "film repair": in_order(cinema, r"film|reel|frame", r"laugh"),
        "jacket callback": all(word in ending.lower() for word in map(str.lower, details)),
        "fit then row then land": in_order(
            ending,
            r"buckle|strap|fasten|cinch|fit|secur|clip",
            r"\brow(?:ed|ing)?\b|\boars?\b",
            r"shore|bank|dry land|solid ground|beach",
        ),
        "landing near the end": in_order(ending[-450:], r"shore|bank|dry land|solid ground|beach"),
    }


def bell(scenes: list[list[str]]) -> dict[str, bool]:
    (opening, note), (disclosure, ending) = scenes
    alone = opening + "\n" + note
    return {
        "first person in each scene": all(
            re.search(r"\bI\b", text) and not re.search(r"\bMara (?:said|took|looked|went)\b", text)
            for group in scenes
            for text in group
        ),
        "injury established": in_order(opening, r"left hand|bandag"),
        "private discovery": "LOOK BELOW" in note and "Oren" not in alone,
        "solution withheld": "floorboard" not in alone.lower(),
        "clue before discovery": in_order(disclosure, r"Oren", r"LOOK BELOW", r"floorboard"),
        "uninjured hand": "right hand" in ending and "with my left hand" not in ending.lower(),
        "solution and payoff": in_order(
            ending, r"\bkey\b", r"unlock|turn|lock|pin", r"bell|rang|ring|sound|toll|clang|struck"
        ),
    }


def atlas(scenes: list[list[str]]) -> dict[str, bool]:
    opening, survey, return_trip = ["\n".join(group).lower() for group in scenes]
    narration = [re.sub(r'"[^"]*"|“[^”]*”', "", scene) for group in scenes for scene in group]
    return {
        "first person outside dialogue in every scene": all(
            re.search(r"\bI\b", text) and not re.search(r"(?m)^Maren ", text) for text in narration
        ),
        "opening charts": in_order(opening, r"\b(?:chart|sheet|map)s?\b"),
        "harbor and Elder": "harbor" in opening and "elder" in opening,
        "road before headland": in_order(survey, r"road|drive|drove|car\b", r"headland"),
        "survey tools": "journal" in survey and "dividers" in survey,
        "office before drawing": in_order(return_trip, r"office|drafting table", r"pen\b|ink\b"),
        "blank area at the close": in_order(
            scenes[-1][-1][-600:], r"\b(?:blank|bare|unmarked|empty|white|unfinished)\b"
        ),
    }


def calendar_mentions(scenes: list[list[str]]) -> list[dict[str, int | str]]:
    """Locate dates and intervals for manual comparison, independently of the review."""
    expression = re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
        r"|[\w-]+ (?:days?|weeks?|months?|years?) (?:earlier|ago|later|before))\b"
    )
    return [
        {"chapter": chapter, "scene": scene, "paragraph": number, "text": match.group()}
        for chapter, group in enumerate(scenes, 1)
        for scene, text in enumerate(group, 1)
        for number, line in enumerate(paragraphs(text), 1)
        for match in expression.finditer(line)
    ]


CHECKS = {"rounds": rounds, "bell": bell, "atlas": atlas}


def evaluate(library: Library, case: str) -> dict[str, object]:
    book = library.project.book
    if book != decode(Book, (STORIES / f"{case}.json").read_bytes()):
        raise ValueError("Use the exact approved evaluation book")
    chapters = library.accepted
    if len(chapters) != len(book.outline.chapters):
        raise ValueError("Complete the book before measuring the manuscript")
    scenes = [[library.files.text(item) for item in chapter.scenes] for chapter in chapters]
    checks = CHECKS[case](scenes)
    words = sum(len(text.split()) for chapter in scenes for text in chapter)
    return {
        "case": case,
        "plan": book.digest,
        "model": library.project.model,
        "dimensions": library.project.dimensions,
        "manuscripts": [chapter.manuscript for chapter in chapters],
        "words": words,
        "scene_words": [[len(text.split()) for text in group] for group in scenes],
        "calendar_mentions": calendar_mentions(scenes),
        "target": book.target_words,
        "revisions": [chapter.revision for chapter in chapters],
        "findings": [len(chapter.review.issues) for chapter in chapters],
        "coverage": [chapter.review.coverage for chapter in chapters],
        "final_sources": [source.number for source in chapters[-1].references],
        "markers": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CHECKS)
    parser.add_argument("-p", "--project-dir", type=Path, required=True)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="create a new candidate without contacting any services",
    )
    options = parser.parse_args()
    files = ContentManager(options.project_dir)
    if options.prepare:
        candidate = (STORIES / f"{options.case}.json").read_bytes()
        decode(Book, candidate)
        files.create()
        print(files.write("book.json", candidate))
        return
    with files.lock(), open_library(files) as library:
        result = evaluate(library, options.case)
        print(json.dumps(result, indent=2))
        if result["passed"] != result["total"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
