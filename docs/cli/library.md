# Search, branch and export

[CLI guide](README.md) · [Draft and revise](writing.md) · [Recover a project](recovery.md)

## Ask the writer

After approval, `saga chat -p dry-atlas "Why does Ivo need the chart?"` asks the approved writer about accepted chapters. Omit the question for a conversation. SAGA sends up to five original paragraphs and four recent exchanges. Check the supplied sources against the answer. Held drafts stay out of search.

A literal hit avoids embedding calls. Otherwise SAGA uses the book’s configured scene vectors and ranks paragraphs by meaning, or looks for a named catalog entry if semantic search is off. For just the source text, use [recall](#find-a-passage). For edits before approval, try [interactive planning](planning.md#interactive-planning).

## Find a passage

```bash
saga status -p dry-atlas --character Maren
saga status -p dry-atlas --chapter 1 --explain
saga recall -p dry-atlas "handprint"
```

* **Character** — use the exact catalog name. Compare the opening description with cited changes in order. A character may appear in scenes that have no recorded fact.
* **Chapter** — use a one-based accepted chapter number. Add `--explain` for sources, earlier passages and the previous ending. For work awaiting acceptance, use [draft inspection](writing.md#inspect-a-draft).
* **Recall** — search accepted paragraphs. Results include chapter, scene, paragraph number and the original text. Up to five case-insensitive substring matches are returned offline.

If there are no literal hits and you [enabled embeddings](setup.md#optional-semantic-search), try a question such as `saga recall -p dry-atlas "Where did Maren first see evidence of water?"`. SAGA ranks paragraphs from up to eight likely scenes. This needs matching settings and the embedding service. The writer and database can stay offline for this lookup.

When checking continuity, compare a request with the later response. Searching for Ivo’s request alone cannot establish whether Maren agreed. The writer uses selected excerpts from up to three earlier chapters, including the previous one, plus relevant cited passages. Give important names and starting facts explicitly in the [scene brief](planning.md#scenes-and-wording).

## Repair story memory

If a book written before 2.0.2 misses names in Japanese prose, start with an offline check. This works in any language.

```bash
saga repair -p kagi --check
```

The check compares saved scene links with current name matching. It flags missed names and changes such as matching a longer name instead of a shorter one. It cannot tell whether a model missed a fact. Finish [held or interrupted chapters](recovery.md#resume-a-book) before repairing.

Keep the original book’s [service settings](setup.md). Choose a **different, empty Neo4j database** for the copy. On a server with multiple databases, use an existing empty database such as `kagi-copy`.

```bash
saga repair -p kagi --full --database kagi-copy
saga status -p kagi-repaired --chapter 1 --explain
```

* **`--full`** rebuilds name links and asks the approved writer to extract facts again from each affected chapter. The copy keeps the original prose, event summaries and embeddings. Check the facts against the cited paragraphs.
* **`--mentions-only`** rebuilds name links without any model calls. Use this in place of `--full` to keep existing facts. If a fact would lose its supporting link, use `--full`.
* **`--force`** adds every accepted chapter to either mode, even when the check finds no changes. Integrity checks still apply.

For a separate server, replace `--database kagi-copy` with `--destination-env copy.env`. Put only `SAGA_NEO4J_URI` and `SAGA_NEO4J_PASSWORD` in that private file, plus `SAGA_NEO4J_USER` and `SAGA_NEO4J_DATABASE` if different from `neo4j`. Use a direct Bolt address. Shell variables still configure the original book.

The copy defaults to a sibling folder ending in `-repaired`. Choose another new path with `--to PATH`. If interrupted, repeat the same repair command with the same settings and leave the hidden repair folder in place. The original book and its database stay intact. To continue the copy, use its path and switch the Neo4j settings to the copy’s database. Keep the same writer and embedding settings.

## Branch a book

Choose the **last accepted chapter to keep**. For another version of chapter two, keep chapter one. Put the new project outside the original in a directory that does not exist yet.

```bash
saga branch -p dry-atlas --after 1 --to second-tide
saga status -p second-tide
```

Edit `second-tide/book.json`. Only the title, length target and unit and chapters after the copied opening may change. Keep `branch.json` and the plan’s branch reference intact. Keep 1–119 accepted chapters and leave at least one chapter to write. Start a new book to change the first chapter.

Select a **different empty Neo4j database** for the branch. Keep the parent’s configuration available so you can restore it when you switch back. After verifying the new configuration, approve the branch.

```bash
saga generate -p second-tide --from-candidate --preview
```

SAGA indexes the copied opening independently. Copied chapters retain their prose and do not consume `--limit`. Continuation scenes use the branch plan and earlier text without repeating the original premise’s ending in the writing prompt.

## Export a manuscript

After accepting every chapter, run the following offline.

```bash
saga export -p dry-atlas
```

SAGA writes `dry-atlas/exports/novel_full.md`. Edit a separate copy. SAGA checks the accepted chapters and refuses to overwrite different content in its export location.

## Back up a project

Stop writes and back up the entire project folder, the corresponding Neo4j database and the matching private configuration together. Store credentials privately. Preserve `saga.sqlite` for approvals and checkpoints, `work/` for saved content, `chapters/` for accepted text and any branch files. A manuscript export alone cannot resume a run.

[CLI guide](README.md) · [Next → Troubleshooting and recovery](recovery.md)
