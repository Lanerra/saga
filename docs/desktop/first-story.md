# Your first story

[Desktop guide](README.md) · [Connect a writer](setup.md)

Try a two-chapter story before committing to a novel. You’ll see how your model handles a reveal, a change of scene and a choice with consequences. You can either open the example below or [create your own plan](#create-your-own-plan).

## Open the sample plan

[The Dry Atlas](../examples/the-dry-atlas.json) is a complete, editable plan for four scenes. You can read and edit it offline on [Linux](../../README.md#install-the-linux-desktop) or [macOS](../../README.md#run-the-macos-desktop).

1. Open the sample link and download the raw JSON. Make a **new, empty folder** in a permanent location, such as `Documents/Dry Atlas`.
2. Put the downloaded file there and rename it `book.json`. Keep the original example separate so you can start again.
3. Launch SAGA. If prompted for a model, choose **Work offline**. Use **Open folder…** and select the folder containing `book.json`.
4. Look for **The Dry Atlas** and **0 of 2 chapters accepted**. Open **Edit plan** and try changing the title. Choose **Save plan**.

The sample lives in the folder you chose. Use **Open folder…** again if it disappears from the library list. Connect a writer in [Settings](setup.md) before drafting. Continue at [Check the plan](#check-the-plan).

## Create your own plan

With a [connected writer](setup.md), choose **New story** at the top left. In **What happens in your story?**, describe the conflict. Give the model a person, a disturbance and a decision. Try this premise.

> Maren, a mapmaker, wakes to find the ocean missing from every chart. The harbor is dry. Ivo wants her to redraw the coast from memory before the noon bell. What can she honestly put on a chart that other people will trust?

If you need a starting point, try [Brainstorm](planning.md#brainstorm-with-your-writer), [Inspiration](planning.md#find-or-change-a-name) or an [image reference](planning.md#image-references). **Undo** and **Redo** here cover premise and voice edits.

For **Voice and style**, try *Quiet fantasy in first person, past tense. Maren narrates. Show fear through the small movements of her hands.*

![New story fields for voice, chapters, scenes, length and unit, revisions and strict review](images/new-story.png)

| Control | How to use it |
| --- | --- |
| **Chapters** and **Scenes per chapter** | Try 2 of each. Every chapter has the same number of scenes. Choose this before planning. |
| **Total length** | Choose **Words** and try 1,600 for about 400 words per scene. The target covers the whole book. |
| **Automatic revisions** | Leave at 1 for a single automatic repair pass or set 0 for none. You can still revise manually. |
| **Require a clear review before acceptance** | Leave unchecked to decide disputed findings yourself. Check it for [strict review](review.md#decide-whether-to-accept). |

Choose **Create plan**. The model’s proposal will vary from the sample. You can still change the story, target and unit in **Edit plan**. To change the review mode, automatic pass limit or number of scenes per chapter in the desktop, start a new plan.

## Check the plan

Open [Edit plan](planning.md). Read just the last line of each scene in order. Does something change each time? In the sample, the charts agree, a handprint is wet, the water rises, and Ivo holds the chart to the light. If the first scene already explains the mystery, move that explanation later.

![Edit plan and Approve and draft controls below the plan](images/approve.png)

**Save plan** keeps it editable. **Approve and draft** locks the plan and its connections, then writes the first chapter for review. Check the narrator, places and ending before approving.

## Make one deliberate edit

1. Read **Manuscript** once before opening **Review**. In the sample, who asks for the channel to be drawn from memory?
2. Find that action under **Evidence**. Follow its paragraph link, or read scene two if it says **Missing**. If the passage gives Maren the idea, [revise scene two](review.md#choose-a-revision).
3. Try *Let Ivo make the request in direct speech. Maren gives no answer. Keep the wet handprint as the final image.* Choose **Apply and review**.
4. Read **Changes since the last draft** and the new ending. Choose **Accept chapter** when satisfied. Wait for the accepted count to reach one.

## Finish the book

In [Memory](memory.md), search for a distinctive phrase from the accepted chapter. Then choose **Draft next chapter**. Check that the second chapter follows the first and that the last scene includes `UNSURVEYED` if you kept the sample’s exact rule. Accept the chapter and [export a Markdown copy](branches.md#export-the-manuscript).

Want a different ending? [Branch after chapter one](branches.md#choose-the-split). If a button is missing, [check the current book state](troubleshooting.md#buttons-and-book-state).

[Desktop guide](README.md) · [Next → Planning scenes](planning.md)
