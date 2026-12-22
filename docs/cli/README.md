# Command-line guide

[All guides](../README.md) · [Configure services](setup.md) · [Recovery](recovery.md)

Run `saga --help` for the command list or `saga revise --help` for one command. Every book command takes `-p PATH` (also `--project-dir PATH`). Use the same path for the life of the book.

## Try the example offline

From the root of a checkout with `saga` on your path, copy [The Dry Atlas](../examples/the-dry-atlas.json) to a fresh folder. With an installer-only setup, download the raw JSON into your working directory first and substitute its filename for the source path below.

```bash
mkdir -m 700 dry-atlas && cp docs/examples/the-dry-atlas.json dry-atlas/book.json
saga status -p dry-atlas
```

Expect `Unapproved candidate with 2 chapters`. Try changing `outline.title` in `dry-atlas/book.json`, then run the status check again. You can do this without a model or database.

## Choose a task

| Task | Command or file |
| --- | --- |
| Configure the writer, database and optional embeddings | [saga.env](setup.md) |
| Generate an editable proposal | [bootstrap](planning.md#create-a-proposal) |
| Suggest names, rename and undo | [inspire, rename, undo and redo](planning.md#names-and-edit-history) |
| Talk through ideas or ask about accepted chapters | [chat](planning.md#interactive-planning) and [book questions](library.md#ask-the-writer) |
| Describe an image | [vision](planning.md#describe-a-reference) |
| Refine a proposal before approval | [book.json fields](planning.md#book-fields) |
| Approve the plan or draft one chapter | [generate](writing.md#approve-once) |
| Inspect paragraphs, evidence or changes | [status](writing.md#inspect-a-draft) |
| Rewrite a scene, start fresh or replace text | [revise](writing.md#revise-one-scene) |
| Keep a draft or continue automatically | [accept and generate](writing.md#accept-and-continue) |
| Go from premise to export automatically | [quick](writing.md#run-a-new-story-automatically) |
| Trace a character or find a passage | [status and recall](library.md#find-a-passage) |
| Restore missed name links and facts in a separate copy | [repair](library.md#repair-story-memory) |
| Keep an opening and write a different ending | [branch](library.md#branch-a-book) |
| Save a finished manuscript | [export](library.md#export-a-manuscript) |
| Continue after an error | [Recovery by project state](recovery.md) |

For the sample, [configure services](setup.md), [check the proposal](planning.md#validate-the-plan) and [approve it for a preview](writing.md#approve-once). If you prefer to start with a premise, [generate a new plan](planning.md#create-a-proposal) instead.

The separate `saga desktop` command launches the graphical app when installed. It takes no project path.

[All guides](../README.md) · [Next → Configure services](setup.md)
