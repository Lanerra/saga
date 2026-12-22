# Troubleshooting

[Desktop guide](README.md) · [Model settings](setup.md)

If a book stops, first note the message and the last accepted chapter. Use **Show files** to confirm which folder you have open. Leave the files in place while you identify the next action.

## Buttons and book state

| Symptom | What to do |
| --- | --- |
| **Edit plan** is missing | Approval locks the plan. [Revise the draft](review.md#choose-a-revision) or [branch](branches.md#choose-the-split) after an accepted chapter. |
| **Revise scene** and **Accept chapter** are grey | Select **Manuscript** or **Review**, then choose **Draft** in the chapter selector. A paragraph link may have taken you to an earlier chapter. |
| Only **Accept chapter** is grey | Check **Review** for [exact wording or strict review requirements](review.md#decide-whether-to-accept). |
| **Memory** is grey | Accept the first chapter. Search covers accepted text. |
| **Branch** is missing | Accept at least one chapter to create an opening you can keep. |
| **Export** is missing | Check the accepted count. A reviewed final draft still needs acceptance. |
| A book is missing from the library | Use **Open folder…** on the folder containing `book.json`. Books outside the managed library may need reopening this way. |

## Resume after an interruption

While work is running, choose **Stop** next to the progress message. Wait for the operation to finish stopping. Reopen the book to see its saved state. A model reply that was still in flight may need to run again.

| Last saved state | What to choose |
| --- | --- |
| Planning failed before the book was saved | Reopen **New story** in the same session to retry the premise. |
| The plan is still editable | Correct it with **Edit plan**, then **Approve and draft**. |
| Approved, with no draft waiting | **Draft next chapter** continues saved work and pauses for review. |
| A draft awaits a decision | Read **Review**, then revise or accept. |
| A manual revision was interrupted | Choose **Resume** if shown. If a new revision reports unfinished work, use the resume action. |
| Acceptance failed while recording events and the draft is still held | Restore the model connection and retry **Accept chapter**. |
| A chapter is prepared but has not finished saving | Choose **Resume** to finish that chapter. |
| Repair stopped partway through | Reopen the original book, choose [**Memory → Repair story memory…**](memory.md#repair-story-memory), then **Resume repair**. |

## Model requests

**Find models returns nothing.** Check that the server is running. Check the [writing address](setup.md#connect-the-writer), key and loaded model. If discovery is unavailable, type the served model name and try **Test and continue**.

**Chat works elsewhere but setup fails.** Check that the endpoint accepts OpenAI-compatible chat completions with JSON Schema output. If it rejects the request size, reduce **Output limit (tokens)**. For reasoning models, configure the server to keep analysis separate from the answer.

**The reply stops after five minutes.** Check the saved **Timeout (seconds)**. Set it to `0` for **No limit**, or [reset both generation limits](setup.md#update-an-existing-setup). Check the server’s own timeout if it still stops. If the server is stuck, use **Stop**.

**The reply is truncated.** Check the model’s context and output limits. Reasoning can consume tokens before the answer starts. Leave room for both the prompt and the reply. For an oversized initial plan, try fewer scenes in a new proposal.

**SAGA reports that the request needs more bytes.** The input exceeded **Request limit (bytes)**. A longer timeout cannot fix this. Shorten the input if it is still editable, or raise the byte limit after checking server capacity. Keep an approved plan intact.

## Approved books

**Wrong model or database settings.** Restore the original writer name, service addresses, database and any approved embedding model and dimensions. Refresh credentials in **Settings** if needed.

**Database already in use.** A new book or branch needs its own empty database. Use managed storage or select a fresh external database. To resume an approved book, reconnect its original graph.

**Book busy or files changed.** Close other SAGA sessions using the project and reopen it. For a checksum failure, preserve the folder and [restore a matching backup](branches.md#back-up-a-book). Deleting `saga.sqlite`, replacing an accepted chapter by hand or clearing the graph can lose the information needed to resume.

**Export destination already exists.** Choose a new filename. Keep the project’s export intact and [edit a separate copy](branches.md#export-the-manuscript).

[Desktop guide](README.md) · [Review a draft](review.md) · [Back up a book](branches.md#back-up-a-book)
