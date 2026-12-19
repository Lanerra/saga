# SAGA 2.0

**Semantic And Graph-enhanced Authoring** is a local-first command-line tool
for writing fiction. Start with a premise, edit the plan, and draft one scene
at a time. Read the passages behind a review, revise a scene, or branch from
an accepted chapter to try a different ending. Export the finished manuscript
as Markdown.

SAGA uses Neo4j to connect characters, scenes and events. SQLite saves your
progress between commands. Optional Ollama embeddings help find related
passages in accepted chapters.

**Upgrading from SAGA 1.x?** Back up your original checkout, story files,
settings and database before switching versions. SAGA 2.0 starts new books
in a different format. Keep the old checkout and graph to work on 1.x
stories. There is no automatic migration.

## Getting started

### Set up the services

Use Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), an OpenAI-compatible
chat endpoint with JSON schema output and a **dedicated, empty Neo4j database
for each book**. The graph tests use Neo4j 2026.10.2. SAGA connects to services
you run separately. Its project directory needs a local filesystem supporting
unnamed temporary files and hard links, such as ext4.

From the root of the cloned repository, run the following commands.

```bash
uv sync --locked
cp -n saga.env.example saga.env
chmod 600 saga.env
uv run saga --help
```

Edit your private copy of [saga.env.example](saga.env.example). Set the
served model name, chat base URL, direct Bolt address, database and credentials.
SAGA reads `saga.env` in the working directory. Environment variables with
the `SAGA_` prefix take precedence. Story text goes to the selected model
services. Use local endpoints to keep it on your machine.

For semantic recall, enable all three settings before approval. Use the
Ollama base address without an API path. Leave them unset for graph and
name retrieval alone.

```dotenv
SAGA_EMBEDDING_URL=http://127.0.0.1:11434
SAGA_EMBEDDING_MODEL=qwen3-embedding:0.6b
SAGA_DIMENSIONS=1024
```

Approval binds a book to its models, endpoint addresses and graph. Keep using
those settings when you resume. You can rotate credentials and change
temperatures. `SAGA_PLANNING_TEMPERATURE` defaults to 0.3 for the plan,
`SAGA_PROSE_TEMPERATURE` to 0.8 for writing and revisions, and
`SAGA_REVIEW_TEMPERATURE` to 0.3 for review and indexing. Lower temperatures
can reduce variation. A model can still miss an action or cite the wrong line.

### Plan and preview

Choose a path that does not exist yet. SAGA will create it. Use `-` for a premise from standard input.

```bash
uv run saga bootstrap -p projects/tide --chapters 2 --scenes 2 --words 1600 "A mapmaker loses the ocean"
uv run saga status -p projects/tide
```

Open `projects/tide/book.json`. Check the premise, voice, character names and
places. List only permitted narrators in `viewpoints`. In each chapter, edit
the `scenes` in order. This is the plan the writer will use. Give each scene
one starting situation, an action with a named actor, and a precise last
event or image. For example, a scene in a plan containing Elara and a harbor
could read as follows.

```json
{
  "viewpoint": "Elara",
  "place": "harbor",
  "start": "The chart is blank where the headland should be.",
  "action": "Elara compares the northern headland with her survey notes.",
  "turn": "She puts the pencil away and looks out to sea.",
  "phrases_in_order": []
}
```

Use exact catalog names for `viewpoint` and `place`. If a proposed catalog
has duplicate names or an invalid reference, correct the saved candidate
and recheck with `status`. A malformed model reply can fail before a
candidate is saved. Approval rejects invalid plans.

Use `phrases_in_order` for exact wording that must appear in this scene.
For example, `["LOOK BELOW", "floorboard"]` requires the first occurrence of
the clue to precede the first occurrence of the discovery. Chapter
`required_phrases` may appear in any scene. Both checks are case-sensitive.
Chapter `forbidden_phrases` are checked as case-insensitive substrings in
every scene. Include quotation marks if they matter. Only the author sets
these rules.

```bash
uv run saga generate -p projects/tide --from-candidate --preview
uv run saga status -p projects/tide --draft --explain
```

`--from-candidate` approves once. Leave `book.json` intact afterward.
`--preview` holds the next reviewed chapter before any automatic repair.
Read the numbered prose, evidence, transitions and earlier passages.
Check the actor, time, location and ending yourself. A zero evidence value
means the reviewer could not find the event. A valid paragraph number
proves only that the paragraph exists.

### Keep, revise or start a scene over

Choose one action for a held draft. The editing examples are alternatives.
Use the actual scene number and wording from your draft.

```bash
uv run saga revise -p projects/tide --scene 2 "Keep the conversation but let Elara notice the tide."
uv run saga revise -p projects/tide --scene 2 --redraft "Stay with Elara at the rail. End on the empty chart."
uv run saga revise -p projects/tide --scene 2 --replace "blue ink" "black ink"
```

A normal revision includes the text to edit. `--redraft` sends the
approved brief and your direction without the rejected scene. Use `-` to
read either direction from standard input. `--replace` skips the writer
and changes one unique passage exactly. Every edit preserves the other
scenes, reviews the whole chapter and pauses. `--explain` shows a diff
from the previous draft.

```bash
uv run saga status -p projects/tide --draft --explain
uv run saga accept -p projects/tide
uv run saga generate -p projects/tide
uv run saga export -p projects/tide
```

`accept` publishes the exact held text. For new books in author mode,
you can accept a disputed model finding. The decision and findings stay
in the record. Exact rules cannot be overridden. SAGA also flags repeated
“I” in apparently unquoted paragraphs when the style explicitly calls for
third person. This is a limited reading aid. An author can allow an
intentional exception. After approval, indexing records one event per
scene and facts with paragraph references. A model can still misinterpret
a fact. Compare it with the original passage.

### Automatic runs and recovery

For an automatic first run, give `quick` a new path and its own empty graph.
It proposes and approves the plan, then runs through export unless it hits
an error or needs a decision.

```bash
uv run saga quick -p projects/station --chapters 1 --scenes 1 --words 460 "I keep the lost-and-found desk at the railway station. Tonight someone claims the one thing I thought no one would want back. Write a realistic short story in first person, past tense, with a quiet ending."
```

Without `--preview`, automatic generation continues through the last chapter.
Use `--limit 1` for one chapter at a time. The word target covers the whole
book. The writer adjusts later scene budgets by at most 25% to compensate for
drift. Prose is never cut to meet the target.

In author mode, automatic repairs address exact wording rules only.
A blocking review concern, missed event or inconsistent transition pauses
publication. Suggestions alone can remain open. Choose `--strict` at
creation to attempt repairs for all findings and require a clear review.
`--revisions` sets the pass limit, one by default. SAGA stops when the
text stays unchanged or the number of repairs does not decrease.

* If a draft is held, read `status -p PATH --draft --explain`. Use `revise`
  or `accept`. Repeating `generate` will keep waiting for your decision.
* After an interruption, run `uv run saga generate -p PATH`. An interrupted
  manual revision resumes with its saved direction. If indexing failed
  during `accept` before publication began, repeat `accept`. Use `status`
  to distinguish a held chapter from a prepared publication.
* For request errors, check model availability, context length, the output
  token limit and the request size limit in `saga.env`. Malformed responses
  fail explicitly. Resume after correcting the cause.
* Finish a resumed book with `uv run saga export -p PATH`. Edit a separate
  copy of `exports/novel_full.md`. SAGA refuses to overwrite changed files
  or substitute drafts for missing chapters.

### Look up a passage or try a different ending

```bash
uv run saga status -p projects/tide --chapter 2 --explain
uv run saga status -p projects/tide --character "Elara"
uv run saga recall -p projects/tide "harbor"
uv run saga recall -p projects/tide "What was missing from the chart?"
uv run saga branch -p projects/tide --after 1 --to projects/ebb
```

Replace Elara with an exact character name from your plan. Status and export work offline.
`--character` gives the opening description and cited passages in order.
`--explain` shows the selected memories, earlier ending and supporting
text. The writer sees up to three selected chapters, including the previous
one, plus relevant cited passages. Short selected scenes travel intact.
For longer scenes SAGA keeps nearby text around the strongest paragraph
match, or the beginning and end if embeddings are off.

`recall` returns up to five original passages with chapter, scene and
paragraph numbers. It searches accepted prose only. Case-insensitive
substring matches work offline. If none match and embeddings are enabled,
it ranks paragraphs from up to eight likely scenes using the approved
embedding service. This needs matching settings but no running chat service
or graph. Semantic hits can be unrelated to the question.

A branch copies the approved plan and only the accepted opening into a
new candidate. Keep `branch.json` and its reference intact. Edit the title,
word target or future chapters in the new `book.json`. Leave at least one
chapter to write. New scene-based continuations use the copied opening
and the branch plan without the original premise's ending. Configure a
**different empty database**, then use
`uv run saga generate -p projects/ebb --from-candidate --preview`.
The copied chapters keep their text and are indexed independently.
They do not consume `--limit`.

Keep the whole project and its matching graph together. `saga.sqlite`
contains approval, the publication ledger and LangGraph checkpoints.
`work/` holds checksum-addressed content. `chapters/` holds accepted
prose. Pre-release books with `beat` and `requirements` keep their
original planning, repair and approval rules. They still require missing
outcomes to be repaired, even for explicit acceptance. Continue with
`generate` using the same approved services. Older records can lack
paragraph citations or scene vectors. Do not edit approved plans to
convert them.

## Development

In [saga/](saga/), start with `cli.py` and `workflow.py`. Recovery
lives in `draft.py`, source selection in `memory.py` and the offline
views in `inspection.py`. The writing instructions are in `prompts/`.
See `story.py` for typed records, `author.py` for request construction,
`model.py` for model access, and `content.py`, `library.py` and `graph.py`
for persistence.

From the repository root, run `uv run pytest`, `uv run mypy .`, `uv run ruff check .`
and `uv run ruff format --check .`. The live graph test requires an
explicitly disposable empty loopback database. It leaves synthetic data
there. Use `uv run pytest --disposable-neo4j=/absolute/path/to/test/saga.env`
only with a fresh test database.

To test real writing, choose `rounds` for a five-chapter rescue, `bell`
for a private clue, or `atlas` for nine scenes. Use a new path and empty
database for each run. Keep the plan unchanged. Resolve any holds before
scoring and report edits separately.

```bash
uv run python -m saga_tests.evaluate rounds --prepare -p projects/check-rounds
uv run saga generate -p projects/check-rounds --from-candidate
uv run python -m saga_tests.evaluate rounds -p projects/check-rounds
```

The last command checks sealed prose offline. It reports counts, hashes,
revisions, evidence, calendar references and selected text markers.
A missed marker exits with status 1. Read the passages to judge intent,
continuity and quality.

## License

SAGA is available under the [Apache License 2.0](LICENSE).
