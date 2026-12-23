# SAGA 2.0

**Semantic And Graph-enhanced Authoring** helps you write fiction with a local
model. Start with a premise, shape the plan and review one chapter at a time.
Follow a character back to the paragraph where something changed, try a
different ending, or export the finished story as Markdown.

**[SAGA 2.0 author’s guide](docs/README.md)** · [Desktop](docs/desktop/README.md) · [Command line](docs/cli/README.md) · [Try a sample story](docs/desktop/first-story.md#open-the-sample-plan)

[Linux installation](#install-the-linux-desktop) · [macOS installation](#run-the-macos-desktop)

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

## Run the macOS desktop

Use a local APFS volume and a signed-in Mac desktop. With [Homebrew](https://brew.sh)
installed, run these commands in Terminal. If you already have a checkout,
open its folder and start at the `brew install` step.

```bash
git clone https://github.com/Lanerra/saga.git
cd saga
brew install uv neo4j openjdk@21
uv sync --locked --python 3.12 --extra desktop
./start-mac.sh
```

Run `./start-mac.sh` from this folder next time. SAGA starts a private graph
for each book on demand. Leave the Homebrew Neo4j service stopped for this
setup. Managed storage supports Neo4j **2026.10.2 through 2026.11.x**.
Check `brew list --versions neo4j` before upgrading. If Homebrew offers a
newer release, use **Work offline** or [configure a dedicated external
database](docs/desktop/setup.md#choose-story-memory) for a new book.
Keep existing books with their original storage.

For a terminal-only or SSH session, use the [CLI setup guide](docs/cli/setup.md).
The Bash installer is for Linux.

## Write your first story

Follow [The Dry Atlas walkthrough](docs/desktop/first-story.md) for a two-chapter
example, including [screenshots of the plan editor](docs/desktop/planning.md).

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

Writing in Japanese, Chinese or Thai? Request the language in your premise
and choose [**Total length → Characters**](docs/desktop/planning.md#story)
or use [`--characters 4000`](docs/cli/planning.md#character-targets) for a
4,000-character book. Use the same names in the plan and prose so SAGA can
link them to scenes even without spaces. For older books, use [**Repair story
memory**](docs/desktop/memory.md#repair-story-memory) on the Memory tab or [check the book offline](docs/cli/library.md#repair-story-memory)
to restore missed links in a separate copy.

Try [Brainstorm](docs/desktop/planning.md#brainstorm-with-your-writer) for help
with a premise or scene. Review proposed edits before applying them.
[Inspiration](docs/desktop/planning.md#find-or-change-a-name) suggests names
offline. A vision-capable writer can [describe a reference image](docs/desktop/planning.md#image-references)
on request. After accepting a chapter, [Ask](docs/desktop/memory.md#ask-about-the-book)
shows passages behind the writer’s answer.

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
- **Delete book…** moves the selected book, its private graph and its
  connection settings to the Trash. See
  [what is removed](docs/desktop/branches.md#delete-a-book).
- **Settings** changes defaults. Approved books keep their model names,
  addresses and database. With matching connections you can update keys,
  temperatures, timeouts and output limits.
- **On Linux**, close SAGA and rerun the latest installer. To remove the
  app, run `bash saga-install.sh --uninstall` using the downloaded script.
  Both operations preserve books, graphs and preferences.
- **On macOS**, close SAGA, run `git pull --ff-only` in your checkout, and
  repeat the `uv sync` step above. To uninstall, remove only the checkout
  after checking it for personal files. Keep the data and settings below.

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

The [command-line guide](docs/cli/README.md) covers the same story workflow
with terminal commands and editable JSON. Start with the
[offline sample](docs/cli/README.md#try-the-example-offline) or
[configure your services](docs/cli/setup.md) to write a new book.

[Plan a book](docs/cli/planning.md) · [Draft and revise](docs/cli/writing.md) · [Search, branch and export](docs/cli/library.md) · [Recovery](docs/cli/recovery.md)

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
It creates its own temporary stores. On a Mac with the supported Homebrew
dependencies, pass `--managed-runtime="$PWD/.venv/nonexistent-runtime"`
with an absent path to exercise Homebrew discovery. The five tests that
run the Linux installer are skipped on macOS.
On Linux, run `uv run pytest saga_tests/test_installer.py --live-installer` to download
dependencies and test installation, replacement and removal under a temporary home.

For desktop development use `uv run --extra desktop saga desktop`.
On Linux, after changing shipped sources, README or packaging, review the new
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
