# Branches, exports, backups and deletion

[Desktop guide](README.md) · [Review and revision](review.md) · [Recovery](troubleshooting.md#approved-books)

To change a current draft, [revise a scene](review.md#choose-a-revision). To explore a new direction after accepting chapters, branch. To edit a finished manuscript in another program, export.

## Choose the split

Choose the last accepted chapter you want to **keep**. The branch includes that chapter. The first chapter you can change comes immediately after it.

| What you want | What to keep |
| --- | --- |
| A different chapter two in [The Dry Atlas](first-story.md#open-the-sample-plan) | Through chapter one |
| A new ending for an eight-chapter book | Through chapter seven |
| A sequel with the same cast | Through the last chapter, then add at least one new chapter if there is room |
| A different opening scene in an accepted first chapter | Start a new book. A branch must keep at least one accepted chapter. |

## Write the alternative

![Keep the opening through chapter one in the branch dialog](images/branch.png)

1. Open the original book and select **Branch…** above the reading pane. Enter the chapter number in **Keep the opening through chapter**. SAGA creates a separate proposal and opens its editor.
2. Give it a distinctive title. In **Chapters and scenes**, edit the chapters after the split or choose **Add chapter**. You can also change the total length and unit for the whole book, including the copied opening.
3. Leave at least one chapter to write after the opening. A branch can keep up to 119 chapters of the 120-chapter maximum. The premise, voice, setting, catalog and copied scenes stay fixed.
4. Check the first new scene against the last copied paragraph. For example, keep the wet handprint in chapter one but let Maren discover a second print instead of rising water. Update the final scene too, since she no longer has a depth measurement. Check any inherited [wording rules](planning.md#exact-wording), then choose **Save plan**.
5. With managed storage, SAGA gives the branch its own graph. With external storage, select a **different empty database** in [Settings](setup.md#choose-story-memory) before approval. Choose **Approve and draft**.

SAGA indexes the copied chapters in the branch without rewriting their prose. Your original stays separate. Keep `branch.json` with the new book.

## Export the manuscript

![Show files, Branch and Export above a finished manuscript](images/finished.png)

**Export** appears at the top right after every chapter is accepted. Choose a new `.md` filename outside the project for editing or sharing. SAGA also creates `exports/novel_full.md` inside the book folder. If a destination already contains different text, choose another name.

You can export a complete book offline. Keep the in-project copy and accepted chapter files intact. Edit your separate copy in your preferred writing tool.

## Back up a book

Close SAGA and any other sessions writing to the book. Back up the following together, including any folders you opened from outside the library. **Show files** locates the active book.

| Default location | What to preserve |
| --- | --- |
| `~/.local/share/saga/books/` | Entire book folders, including plans, checkpoints, accepted text and working files |
| `~/.local/share/saga/graphs/` | Private managed databases |
| `~/.config/saga/` | Preferences, credentials and book-specific connection records |

If you set absolute `XDG_DATA_HOME` or `XDG_CONFIG_HOME` paths, use the corresponding `saga/` directories there. For external Neo4j, back up the matching database separately. Store backups privately because settings contain plaintext secrets.

Restore the matching set to its original paths. A Markdown export preserves the prose alone. Resuming work requires the book, its graph and connection settings. See [update and uninstall instructions](../../README.md#pause-update-or-uninstall).

## Delete a book

Select the book in **Your library** and choose **Delete book…** below the list. Check the title and folder, then choose **Move to Trash**. Everything in the book folder goes, along with its private managed graph and its saved connection settings. Removing the book folder by hand leaves the other two behind.

SAGA keeps [unfinished memory repairs](memory.md#repair-story-memory) by default because another copy of the book may still be able to resume them. To move them to the Trash too, check the box in the confirmation dialog. If there are several repairs, the dialog shows the count and the checkbox applies to **all** of them.

Branches and finished **Repaired ·** copies are separate books and stay. An external database also stays, so clear it yourself before using it for another book. SAGA refuses to delete a book that another session is using, or whose folder changed since the library was shown. Select the book again in that case. A folder without `book.json` is never offered for deletion. The book folder moves last. If any part cannot be moved, SAGA puts back what it moved without replacing anything created since, and names any part it had to leave in the Trash. A damaged book can still be deleted. If its connection settings are unreadable, its private graph stays in `graphs/` and SAGA says so.

The book can add up to three items to the Trash. Each unfinished repair you move can add up to three more. To recover the book or resume a repair, restore the matching items under their original names and paths. See [Back up a book](#back-up-a-book) for the default locations.

- Restore the folder containing `book.json` to `books/` or to its original location outside the library.
- For each repair you want to resume, restore its hidden `.NAME.repair` folder to `books/`.
- For the book and each restored repair, return any private graph folder containing `data` and `conf` to `graphs/` and the corresponding connection record to `~/.config/saga/books/`.

Connection records contain keys and passwords in plaintext while they are in the Trash.

[Desktop guide](README.md) · [Plan a new scene](planning.md#chapters-and-scenes) · [Troubleshooting](troubleshooting.md)
