# CLI troubleshooting and recovery

[CLI guide](README.md) · [Service settings](setup.md) · [Backup](library.md#back-up-a-project)

## Resume a book

Use Ctrl+C to interrupt a request. Wait for SAGA to exit, then check the saved state with `saga status -p dry-atlas`. Substitute your project path in every example.

| State | Next action |
| --- | --- |
| Planning failed before a folder was created | Fix the request and retry [bootstrap](planning.md#create-a-proposal). If a plan was saved, inspect that file first. |
| Unapproved candidate | Edit `book.json`, check it with `status`, then [approve once](writing.md#approve-once). |
| Approved, no draft waiting | `saga generate -p dry-atlas --preview` continues from saved work and pauses at review. A partly received reply can be requested again. |
| Held draft | `saga status -p dry-atlas --draft --explain`, then [revise or accept](writing.md#revise-one-scene). Repeating automatic generation leaves the decision open. |
| Interrupted manual revision or unfinished draft work | `saga generate -p dry-atlas` resumes the saved direction. Inspect the completed revision before another edit. |
| Acceptance failed during indexing and the draft remains held | Restore the connection and repeat `saga accept -p dry-atlas`. |
| Chapter prepared for publication | `saga generate -p dry-atlas --limit 1` finishes saving the prepared chapter. |
| All chapters accepted | `saga export -p dry-atlas` creates the manuscript, including after an interrupted `quick` run. |

## Model requests

* **Timed out** — check the working directory’s `saga.env` and exported variables. `SAGA_TIMEOUT_SECONDS=0` removes the writing deadline. Check the server’s own limits too.
* **Truncated reply** — check `SAGA_MAX_TOKENS` and available model context. Reasoning can consume tokens before the answer. If the server rejects a large output allowance, reduce it to leave room for input.
* **Request needs more bytes** — the input and schema exceeded `SAGA_MAX_REQUEST_BYTES`. Shorten editable input or raise the byte limit if the server supports it.
* **Invalid response** — verify the served model supports JSON Schema and returns the final answer separately from internal reasoning. [Check the endpoint](setup.md#set-up-the-services).

## Project errors

**Already approved** means you should omit `--from-candidate`. If SAGA asks for the original services, check model names, addresses, database and embedding dimensions. Never empty a graph to resume a book.

For a busy project, close the other writer. If a checksum fails, preserve the folder and restore a [matching backup](library.md#back-up-a-project). Keep the approved plan, chapters and checkpoint files intact.

Pre-release plans with `beat` and `requirements` keep their original review rules. Missing outcomes still block explicit acceptance. Older records can lack paragraph citations or scene vectors. Resume with the same services and leave approved plans in their original format.

[CLI guide](README.md) · [Draft and revise](writing.md) · [Search and export](library.md)
