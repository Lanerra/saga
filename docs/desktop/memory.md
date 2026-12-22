# Characters and memory

[Desktop guide](README.md) · [Review evidence](review.md#read-the-evidence) · [Enable semantic search](setup.md#choose-story-memory)

Use **Characters** to follow a person, **Memory** to find a passage and **Review** to check the current draft. The first two draw their history from accepted chapters. A scene waiting for your decision has not joined that history yet.

## Ask about the book

After accepting a chapter, choose **Ask** beside the book title. Ask *Why does Ivo need the chart?* The writer gets up to five passages from this book’s accepted prose and the last four exchanges. SAGA tries literal matches first. With [embeddings](setup.md#choose-story-memory), it can then search by meaning. Otherwise, include the exact name or try a phrase from the book.

Read the retrieved paragraphs and locations below each answer to verify it. The model may miss details or make an inference. This conversation leaves the book unchanged. Use [Brainstorm](planning.md#brainstorm-with-your-writer) for proposals.

## Follow a character

1. Open **Characters** and choose a name. The first description is the character at the opening of the book.
2. Under **Cited passages**, follow a link to the manuscript. Look at the speaker and surrounding action. A remembered promise can be broken in a later scene.
3. Compare the passages in story order. If the character page misses a moment, try searching for the object, place or words involved.

![Ivo’s description and a link to his request in chapter one](images/character.png)

The list follows facts the model recorded about the character. Some appearances may have no citation. The opening description stays the same as events unfold.

## Search for a passage

After accepting a chapter, open **Memory**, enter a phrase and press Enter or choose **Search**. Click a result to jump to the original paragraph.

![Searching for handprint returns the passage and a link to the second paragraph](images/memory.png)

| What you remember | Try | What to expect |
| --- | --- | --- |
| The exact object | `handprint` | Case-insensitive substring matches in accepted paragraphs. Works offline. |
| A particular line | A few consecutive words copied from the manuscript | Narrower results. Leave out quotation marks unless they appear in the text. |
| Only the idea | `Where did Maren first see evidence of water?` | With embeddings enabled, SAGA can rank related passages when it finds no literal match. |

Search returns up to five original passages. Literal hits take priority. If you get five unhelpful hits for `water`, try a more distinctive phrase. Semantic search considers up to eight likely scenes and ranks their paragraphs. It can return a similar event involving the wrong person.

## Repair story memory

Opening a book checks its accepted scenes locally. Older stories may have missed names without spaces, such as *美咲* in *美咲は*. If SAGA finds changed name links, choose **Review repairs** or **Dismiss**. You can always open **Memory → Repair story memory…** after accepting a chapter.

![Repair choices, Force checkbox and the writer address](images/repair.png)

1. Finish any interrupted chapter or [held draft](review.md) in the original first.
2. Choose **Full repair** to rebuild name links and ask the book’s writer to extract facts again from affected chapters. Check the writer address before sending prose. **Quick repair** rebuilds name links without calling a model. It keeps existing facts. If a fact loses its supporting name, use **Full repair**.
3. Optional **Force** includes every accepted chapter, even if the check found no changes. With Full repair this sends all accepted chapters to the writer.
4. Choose **Repair**. SAGA verifies the manuscript and opens a **Repaired ·** copy in your library. Check [character citations](#follow-a-character) before continuing in that copy. Your original book and its graph stay intact.

SAGA uses a new private graph by default. For a book on your own server, you can instead set a different empty database in [Settings](setup.md#choose-story-memory) and select **Use the external database in Settings**.

If you stop partway through, reopen the **original** book before accepting more chapters. Return to **Repair story memory…**, keep the same options and choose **Resume repair**. SAGA reuses saved work.

## Help the writer carry a detail forward

SAGA draws on selected earlier scenes, the previous chapter’s ending and relevant cited passages. Long scenes may be excerpted. Look for **Passages from earlier chapters** in Review to see what was available.

Suppose Ivo asks for a chart in chapter one and chapter two has him thanking Maren for an agreement she never made.

1. Find the request in **Memory**. Read through Maren’s reply or silence.
2. Look for a later agreement. A request and a promise are different events.
3. If chapter two is a draft, [revise the scene](review.md#choose-a-revision). Try *Ivo asked for the chart yesterday. Maren never agreed. Let him ask again without thanking her.*
4. If the error is in an accepted chapter, [branch before it](branches.md#choose-the-split).

When planning later scenes, put essential facts in **At the start** and use names that match the catalog. A search helps you find evidence. Searching alone does not edit the plan or manuscript.

[Desktop guide](README.md) · [Next → Branches, exports and backups](branches.md)
