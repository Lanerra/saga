# SAGA 2.0

**Semantic And Graph-enhanced Authoring** helps you write fiction with a local
model. Start with a premise, shape the plan and review one chapter at a time.
Follow a character back to the paragraph where something changed, try a
different ending, or export the finished story as Markdown.

## Install the Linux desktop

Have a writing model running in **Ollama, LM Studio, llama.cpp** or another
OpenAI-compatible server with JSON Schema support. SAGA uses the model you
choose. It does not download model weights.

```bash
curl -fsSL https://raw.githubusercontent.com/Lanerra/saga/master/install.sh | bash
```

The [installer](install.sh) prepares Python, the desktop, Java and private
Neo4j Community storage for your user, then opens SAGA. No sudo, database
passwords to choose or configuration files to edit. Open **SAGA** from
your applications menu next time, or run `~/.local/bin/saga-desktop`.

![SAGA showing an example manuscript, its review and a second ending in the library](assets/saga-desktop.png)

<details>
<summary>Requirements, inspect before running, or install from a checkout</summary>

Use a Linux desktop with glibc 2.34+ on x86-64 or 2.39+ on ARM64. The
installer needs Bash, curl, tar, coreutils, flock, dpkg-deb and the usual
Qt desktop libraries. On a minimal Debian or Ubuntu desktop, check
`libxcb-cursor0`, `libxkbcommon-x11-0`, `libgl1` and `libegl1` if startup
reports missing libraries. Allow about 2 GB of free space for installation
and more for your model and books. Store books on a local filesystem such
as ext4 with hard links and unnamed temporary files.

To review the script before executing it, download it first.

```bash
curl -fsSLo saga-install.sh https://raw.githubusercontent.com/Lanerra/saga/master/install.sh
less saga-install.sh
bash saga-install.sh
```

From a matching checkout, use `bash install.sh --source .`. Both paths
download dependencies. The script checks the application source against
its embedded SHA-256 checksum, verifies the uv, Java and Neo4j archives
and installs locked Python packages. The script itself must come from a
source you trust.

Use `--no-launch` to skip opening the desktop. Use `--external-neo4j` to
skip installing Java and Neo4j if you will supply a dedicated database
for each book. Run `bash install.sh --help` for all options.

</details>

## Write your first story

1. **Connect a writing model.** Choose a provider and check the server
   address. Select **Find models** or enter a model name, then choose
   **Test and continue**. SAGA tests a short structured reply without
   sending story text.
2. **Choose story memory.** Leave the defaults and select **Check and
   save**. SAGA gives each book its own local graph. You can enable
   embeddings from Ollama or an OpenAI-compatible server for search by
   meaning before approving the plan. SAGA checks the model and measures
   its vector size.
3. **New story** opens a short form. Try *A mapmaker wakes to find the ocean
   missing from every chart.* Start with two chapters and two scenes each.
   Choose **Create plan**, check the cast and settings, then use **Edit
   plan** to adjust what happens and where each scene ends.
4. **Approve and draft** locks the plan and writes the first chapter.
   Read **Manuscript** and follow the paragraph links in **Review**.
   **Revise scene** lets you give direction, start fresh, or edit the
   words yourself. Each option pauses for another review.
5. **Accept chapter** saves the reviewed prose. Continue one chapter at a
   time or choose **Write remaining** to accept chapters automatically as
   they pass review. **Export** saves a Markdown copy when the book is complete.

Reviews can miss events or cite the wrong passage. In author mode you can
accept a disputed finding and keep it in the record. Strict review requires
clear findings. Exact wording rules always apply. **Characters** and
**Memory** link to accepted passages. **Branch** copies an accepted opening
to a separate book so you can try a different ending.

### Reasoning models and slow replies

SAGA allows up to **65,536 output tokens per reply** and waits for the
writer to finish by default. Some models count reasoning toward that
limit. If your server rejects the request, lower the output limit to
leave room for the prompt in the model’s context window.

Updates keep saved settings. To switch to the new defaults, open
**Settings → Advanced generation settings**, select **Reset output and
timeout**, then test and save. **No limit** lets the writer take as long
as it needs. Choose **Stop** if the server stalls, or enter a positive
timeout in seconds for unattended writing.

### Pause, update or uninstall

- **Stop** interrupts work. Reopen the book from the library to continue
  from a saved step. **Work offline** lets you read existing books without
  configuring a writer. Use **Show files** to locate an open book.
- **Settings** changes defaults. Approved books keep their model names,
  addresses and database. With matching connections you can update keys,
  temperatures, timeouts and output limits.
- To update, close SAGA and rerun the latest installer. To remove the
  app, run `bash saga-install.sh --uninstall` using the downloaded script.
  Both operations preserve books, graphs and preferences.

### Where your work goes

Story text goes to the model services you select. Use local addresses to
keep it on your own machine. SAGA runs a native desktop and stores workflow
checkpoints in SQLite. Managed Neo4j uses an authenticated loopback connection
while you work. An external database is your responsibility to back up.

Close SAGA and back up **all three** locations together. Restore them at
the original paths. Keep the settings backup private. Keys and passwords
are stored in owner-only files in plaintext.

| Default location | Contents |
| --- | --- |
| `~/.local/share/saga/books/` | Plans, accepted chapters, checkpoints, drafts and exports |
| `~/.local/share/saga/graphs/` | Managed graph data |
| `~/.config/saga/` | Preferences and per-book connection settings |

SAGA respects absolute `XDG_DATA_HOME` and `XDG_CONFIG_HOME` paths. Application
files live separately under the data directory in `saga/app/`.

**Upgrading from SAGA 1.x?** Back up the original checkout, story files,
settings and database. Keep that environment to work on 1.x stories. SAGA
2.0 uses a different format and does not migrate 1.x data.

## Command line

The optional CLI uses the same authoring code. Run `saga --help` for
commands or `saga desktop` to open the library. You can use `status` and
`export` on desktop books offline. For CLI-managed writing, supply your
own service settings and dedicated Neo4j database.

<details>
<summary>CLI setup, authoring, recovery and examples</summary>

### Set up the services

Use Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), an OpenAI-compatible
chat endpoint with JSON Schema output and a **dedicated, empty Neo4j database
for each book**. The graph tests use Neo4j 2026.10.2.

From the root of the cloned repository, run these commands.

```bash
uv sync --locked --no-dev
cp -n saga.env.example saga.env
chmod 600 saga.env
source .venv/bin/activate
saga --help
```

The examples use `saga` in the activated environment. The desktop installer
also supplies this command at `~/.local/bin/saga`.

Edit your private copy of [saga.env.example](saga.env.example). Set the
served model name, chat base URL, direct Bolt address, database and credentials.
SAGA reads `saga.env` in the working directory. Environment variables with
the `SAGA_` prefix take precedence. Story text goes to the selected model
services. Use local endpoints to keep it on your machine.

For existing `saga.env` files, set `SAGA_MAX_TOKENS=65536` and
`SAGA_TIMEOUT_SECONDS=0` to use the new defaults. Zero disables the
writing deadline. Press Ctrl+C to interrupt a stalled request. A positive
value sets a deadline in seconds per model request. Connections and
embeddings still have time limits when the writing deadline is off.
`SAGA_MAX_REQUEST_BYTES` limits the input, including the JSON schema.

For semantic recall, enable all three settings before approval. Use the
Ollama base address without an API path, or the base address of an
OpenAI-compatible server ending in `/v1`, which SAGA calls at
`/embeddings`. Leave them unset for graph and name retrieval alone.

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
saga bootstrap -p projects/tide --chapters 2 --scenes 2 --words 1600 "A mapmaker loses the ocean"
saga status -p projects/tide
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
saga generate -p projects/tide --from-candidate --preview
saga status -p projects/tide --draft --explain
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
saga revise -p projects/tide --scene 2 "Keep the conversation but let Elara notice the tide."
saga revise -p projects/tide --scene 2 --redraft "Stay with Elara at the rail. End on the empty chart."
saga revise -p projects/tide --scene 2 --replace "blue ink" "black ink"
```

A normal revision includes the text to edit. `--redraft` sends the
approved brief and your direction without the rejected scene. Use `-` to
read either direction from standard input. `--replace` skips the writer
and changes one unique passage exactly. Every edit preserves the other
scenes, reviews the whole chapter and pauses. `--explain` shows a diff
from the previous draft.

```bash
saga status -p projects/tide --draft --explain
saga accept -p projects/tide
saga generate -p projects/tide
saga export -p projects/tide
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
saga quick -p projects/station --chapters 1 --scenes 1 --words 460 "I keep the lost-and-found desk at the railway station. Tonight someone claims the one thing I thought no one would want back. Write a realistic short story in first person, past tense, with a quiet ending."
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
* After an interruption, run `saga generate -p PATH`. An interrupted
  manual revision resumes with its saved direction. If indexing failed
  during `accept` before publication began, repeat `accept`. Use `status`
  to distinguish a held chapter from a prepared publication.
* For request errors, check model availability, context length, the output
  token limit and the request size limit in `saga.env`. Malformed responses
  fail explicitly. Resume after correcting the cause.
* Finish a resumed book with `saga export -p PATH`. Edit a separate
  copy of `exports/novel_full.md`. SAGA refuses to overwrite changed files
  or substitute drafts for missing chapters.

### Look up a passage or try a different ending

```bash
saga status -p projects/tide --chapter 2 --explain
saga status -p projects/tide --character "Elara"
saga recall -p projects/tide "harbor"
saga recall -p projects/tide "What was missing from the chart?"
saga branch -p projects/tide --after 1 --to projects/ebb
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
`saga generate -p projects/ebb --from-candidate --preview`.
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

</details>

## Development

In [saga/](saga/), start with `service.py` and `workflow.py`. The
entry points in `desktop/` and `cli.py` share these operations. Recovery
lives in `draft.py`, source selection in `memory.py` and the offline
views in `inspection.py`. The writing instructions are in `prompts/`.
See `story.py` for typed records, `author.py` for request construction,
`model.py` for model access, and `content.py`, `library.py` and `graph.py`
for persistence.

From the repository root, run `uv run pytest`, `uv run mypy .`, `uv run ruff check .`
and `uv run ruff format --check .`. The live graph test requires an
explicitly disposable empty loopback database. It leaves synthetic data
there. Use `uv run pytest saga_tests --disposable-neo4j=/absolute/path/to/test/saga.env`
only with a fresh test database. To exercise the managed runtime, use
`uv run pytest saga_tests --managed-runtime="$HOME/.local/share/saga/app/current/runtime"`.
It creates its own temporary stores.
Run `uv run pytest saga_tests/test_installer.py --live-installer` to download
dependencies and test installation, replacement and removal under a temporary home.

For desktop development use `uv run --extra desktop saga desktop`.
After changing shipped sources, README or packaging, review the new
digest from `bash install.sh --check-source .`, update `source_sum` in
the installer, then run the check again. Test the release locally with
`bash install.sh --source . --no-launch` before publishing.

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
