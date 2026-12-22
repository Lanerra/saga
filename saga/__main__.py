"""Parse the command before loading the database and model clients."""

import argparse
from pathlib import Path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="saga",
        description="SAGA 2.0 · Semantic And Graph-enhanced Authoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Run from the directory containing saga.env. Use a new directory and
a dedicated empty Neo4j database for every new book. Story text goes
to your configured model services. Preserve the whole book directory
and its matching database together.

  saga bootstrap -p projects/tide --chapters 2 "A mapmaker loses the ocean"
  # Review or edit projects/tide/book.json before approval
  saga generate -p projects/tide --from-candidate --preview
  saga status   -p projects/tide --draft
  saga revise   -p projects/tide --scene 1 "Make the loss visible in the map"
  saga accept   -p projects/tide
  saga generate -p projects/tide
  saga export   -p projects/tide

For an automatic first run, use quick instead of bootstrap.
Resume any interrupted generation with generate -p PATH.""",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("desktop", help="open the desktop library and guided setup")
    vision = commands.add_parser(
        "vision", help="check vision support, or explicitly describe a local image"
    )
    vision.add_argument("image", type=Path, nargs="?", help="PNG or JPEG to send to the writer")
    vision.add_argument(
        "--confirm-vision",
        action="store_true",
        help="allow an image when your model supports vision but does not advertise it",
    )
    chat = commands.add_parser(
        "chat", help="brainstorm, refine a proposal or ask about accepted chapters"
    )
    source = chat.add_mutually_exclusive_group()
    source.add_argument("-p", "--project-dir", type=Path, help="proposal or approved book")
    source.add_argument("--premise", help="starting idea for a new story")
    chat.add_argument(
        "question", nargs="?", help="one read-only question, omit for interactive mode"
    )
    inspiration = commands.add_parser("inspire", help="suggest one name offline")
    inspiration.add_argument("category", choices=["person", "place", "thing"])
    for name, help_text in (
        ("rename", "preview an entity rename in a proposal, then use --apply to save"),
        ("undo", "undo the last saved proposal edit"),
        ("redo", "restore the last undone proposal edit"),
        ("bootstrap", "propose an editable book.json from a premise"),
        ("quick", "plan, approve, write and export a new book"),
        ("generate", "approve or continue a book from its last checkpoint"),
        ("revise", "rewrite one scene of a reviewed draft and pause for inspection"),
        ("accept", "approve the reviewed prose, subject to exact rules and strict review"),
        ("recall", "find passages in accepted chapters by text or semantic similarity"),
        ("repair", "check story memory or rebuild it in a separate book and database"),
        ("branch", "copy an accepted opening to a new editable book offline"),
        ("status", "inspect the book, a draft, a chapter or a character offline"),
        ("export", "assemble all accepted chapters as Markdown"),
    ):
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.add_argument(
            "-p", "--project-dir", type=Path, required=True, help="exact project path"
        )
        if name == "rename":
            command.add_argument("old")
            command.add_argument("new")
            command.add_argument("--apply", action="store_true", help="save all displayed changes")
        if name in {"bootstrap", "quick"}:
            command.add_argument("premise", help="story idea, or - to read from standard input")
            command.add_argument(
                "--chapters", type=int, default=3, help="chapter count (default 3)"
            )
            command.add_argument(
                "--scenes", type=int, default=3, help="scenes per chapter (default 3)"
            )
            length = command.add_mutually_exclusive_group()
            length.add_argument(
                "--words", type=int, help="total word target (default 650 per scene)"
            )
            length.add_argument(
                "--characters",
                type=int,
                help="total character target excluding whitespace, e.g. for Japanese",
            )
            command.add_argument(
                "--revisions",
                type=int,
                default=1,
                help="automatic revision passes per chapter (default 1)",
            )
            command.add_argument(
                "--strict", action="store_true", help="pause on unresolved findings after revision"
            )
        if name == "generate":
            command.add_argument(
                "--from-candidate", action="store_true", help="approve book.json exactly once"
            )
            mode = command.add_mutually_exclusive_group()
            mode.add_argument(
                "--limit",
                type=int,
                help="maximum chapters to finish this run (default all remaining)",
            )
            mode.add_argument(
                "--preview",
                action="store_true",
                help="hold the next reviewed chapter for acceptance",
            )
        if name == "recall":
            command.add_argument("query", help="phrase or question about the accepted prose")
        if name == "repair":
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--check", action="store_true", help="scan accepted scenes offline")
            mode.add_argument(
                "--mentions-only",
                action="store_true",
                help="rebuild name links without model calls",
            )
            mode.add_argument(
                "--full", action="store_true", help="also extract facts with the approved writer"
            )
            command.add_argument(
                "--force",
                action="store_true",
                help="repair every accepted chapter even if no links are missing",
            )
            command.add_argument(
                "--to", type=Path, help="new book directory (default PATH-repaired)"
            )
            graph = command.add_mutually_exclusive_group()
            graph.add_argument("--database", help="different empty database on the same server")
            graph.add_argument(
                "--destination-env",
                type=Path,
                help="file with only SAGA_NEO4J_* settings for a dedicated empty database",
            )
            command.epilog = "Repeat an interrupted repair with the same options to resume."
        if name == "branch":
            command.add_argument(
                "--after", type=int, required=True, help="last accepted chapter to keep"
            )
            command.add_argument(
                "--to", type=Path, required=True, help="new independent project directory"
            )
        if name == "revise":
            command.add_argument(
                "--scene", type=int, required=True, help="scene number starting at 1"
            )
            edit = command.add_mutually_exclusive_group(required=True)
            edit.add_argument(
                "instructions", nargs="?", help="specific revision request, or - for standard input"
            )
            edit.add_argument(
                "--redraft",
                metavar="DIRECTION",
                help="start from the brief without the rejected text, or - for standard input",
            )
            edit.add_argument(
                "--replace",
                nargs=2,
                metavar=("OLD", "NEW"),
                help="replace one unique passage exactly, then review",
            )
        if name == "status":
            selection = command.add_mutually_exclusive_group()
            selection.add_argument(
                "--chapter", type=int, help="show the selected accepted chapter's editorial notes"
            )
            selection.add_argument(
                "--draft", action="store_true", help="read held prose and review"
            )
            selection.add_argument(
                "--character", help="exact character name for current state and history"
            )
            command.add_argument(
                "--explain",
                action="store_true",
                help="show the selection and cited sources for --chapter or --draft",
            )
    options = parser.parse_args()
    if (
        options.command == "repair"
        and options.check
        and (options.force or options.to or options.database is not None or options.destination_env)
    ):
        parser.error("--check runs offline. Use --mentions-only or --full for repair options.")
    return options


def main() -> None:
    options = arguments()
    if options.command == "desktop":
        from .desktop import main as open_desktop

        open_desktop()
        return

    from .cli import execute

    execute(options)


if __name__ == "__main__":
    main()
