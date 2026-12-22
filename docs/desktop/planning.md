# Planning scenes

[Desktop guide](README.md) · [Your first story](first-story.md) · [Review and revision](review.md)

Open the book and select **Edit plan** below the **Plan** tab while the plan is still a proposal. The three tabs share one **Save plan** button. **Cancel** discards unsaved changes across the tabs. Each scene you approve becomes a writing assignment. The most useful edit is often to move one sentence from the end of a scene to the start of the next.

## Brainstorm with your writer

In **New story** or **Edit plan**, choose **Brainstorm**. Move the floating window beside the form. Start with a question like *What could make a mapmaker afraid to sign a chart?* For an edit, try *Give Ivo a reason to hide the tide chart. Suggest an edit to his description.*

![Example conversation with a proposed edit](images/brainstorm.png)

**Send** shares the current premise and style or the open plan, your question and up to four recent exchanges with your configured writer. **Stop** cancels a request. Closing the editor ends the session.

**Review edits** shows the proposed replacements. Uncheck any you want to skip, then choose **Apply selected**. You can keep talking without accepting edits. If you changed the form during the request, ask again. **Undo** reverses a group of edits. **Create plan** or **Save plan** remains your decision.

The assistant can propose premise and style text, titles, setting, descriptions and scene details across chapters. Add entries and chapters, rename entities and set exact wording yourself. Finish required fields before applying plan edits. For an approved book use [Ask](memory.md#ask-about-the-book).

## Image references

Use **Image…** in **New story** for the premise, beside **Setting** on the **Story** tab for an environment, or below **Characters and places** for the selected entry’s description.

1. Check the writer address and vision status. Opening this dialog checks the server without sending an image. If support is unknown, confirm only if you know the selected model accepts images.
2. **Choose image…** opens a local file. Choose a still PNG or JPEG up to 32 MiB and 32 megapixels. **Analyze** sends a resized copy to that writer. A remote writer receives the image.
3. Check the details and edit the text. **Insert description** appends it to your field. **Undo** removes the insertion. SAGA keeps the text in the plan and leaves the image on your computer.

![Example reference description ready for editing](images/reference.png)

If the writer reports that it cannot see images, [choose a vision-capable writer](setup.md) or type your description directly. You can use a text-only writer for later drafting.

## Story

Use **Title** for the name shown in the library and export. **Premise** is the book’s central problem. **Voice and style** guides every scene. **Setting** describes where and when the book opens. Changing the premise does not regenerate the scenes. Update the affected briefs too.

![Voice and style and Setting in the Story tab](images/voice.png)

Keep **Premise**, **Voice and style** and **Setting** consistent. If you change the narrator from third person to first, look for the old instruction in the premise too. Describe the setting as it stands on the opening page. Save discoveries for the scene where they happen.

Divide **Total length** by chapters and then by scenes per chapter. The [short example](../examples/the-dry-atlas.json) uses 1,600 ÷ 2 ÷ 2, about 400 words per scene. SAGA adjusts later scene targets by up to 25% as the manuscript grows. The target is a pacing guide. SAGA lets each scene finish.

For Japanese, Chinese or Thai, try **Total length → Characters** in **New story** or **Edit plan → Story**. With 4,000 characters across four scenes, the writer starts with about 1,000 per scene. Progress counts punctuation and skips spaces and line breaks. Switching units keeps the number, so check it before approval. Specify the writing language separately in **Voice and style**, for example *日本語で書いてください。*

## Characters and places

Double-click a **Name** or **Description** cell to edit it. Use the **Kind** menu to change a role. **Add entry** inserts a row at the end. Click a row and choose **Remove selected** to delete it. Update references to that entry in the scenes before saving.

![Cast table with Maren marked as narrator, the Kind menus and controls for adding and removing entries](images/cast.png)

[See the full Characters and places tab](../../assets/saga-characterplaces.png)

* Give each entry a distinct name. Use the same spelling and capitalization in the scene fields. Use **Rename** to update references across chapters.
* Choose **character**, **place** or **object**. Include at least one character and one place. Check **Narrates** only for characters who can carry a scene. Ivo can speak without becoming a narrator.
* Describe what each person knows at the opening. Write *Ivo needs a chart for the noon fleet*. If his secret is a later reveal, put the reveal in that later action.
* Name an important object directly in the scene brief. SAGA uses names in the brief to select relevant descriptions and [earlier passages](memory.md#help-the-writer-carry-a-detail-forward).

## Find or change a name

In **New story**, open **Inspiration** to insert a name at the cursor in the premise. In **Edit plan**, select a catalog row first, or use **Add entry** for someone new. Choose **Person**, **Place** or **Thing** in the floating panel. **Generate** gives one fresh suggestion, entirely offline. **Insert** targets the selected entry on **Characters and places**, the book title on **Story**, or the current chapter title on **Chapters and scenes**. Check the active tab before inserting.

![Floating name generator](images/inspiration.png)

Double-click a name or select **Rename** to type your own. For existing names, review the changes before choosing **Apply selected**. Scene locations and narrator references follow automatically. Uncheck any text changes you want to skip, especially wording rules. Matching respects capital letters and whole names. Renaming *harbor* leaves *harbor chart* intact when both appear in the catalog. Check nicknames and other spellings yourself.

Names can touch surrounding text. In *美咲は駅で太郎に鍵を渡した。* SAGA can link 美咲, 駅, 太郎 and 鍵 to the scene. If both 美咲 and 咲 are listed, renaming 咲 leaves 美咲 alone. A single kanji beside another kanji is skipped to avoid changing compounds such as 東京駅. Check the preview for ambiguous matches. Chapters accepted before 2.0.2 keep their original links.

**Undo** and **Redo** work across tabs. A rename takes one undo. **History** loads an earlier saved proposal into the editor for inspection. **Cancel** leaves the saved book alone. **Save plan** keeps up to 20 prior versions in the private book folder. Editing the file outside SAGA may invalidate that history. Copied openings keep their original catalog.

## Chapters and scenes

Choose a chapter at the top of the [Chapters and scenes tab](../../assets/saga-chaptersscenes.png). Edit **Chapter title** just below the selector. Scroll inside the scene list to reach later scenes and the chapter wording rules.

![Maren compares the charts in the At the start, Action and End on fields](images/brief.png)

Choose a **Viewpoint** from the narrators and a **Place** from the catalog. If you just added an entry and it is absent from the list, type its exact name.

| Field | Weak instruction | More useful instruction |
| --- | --- | --- |
| At the start | Maren investigates. | The new harbor chart shows no water. Three older charts lie rolled on the shelf. |
| Action | A discovery is made. | Maren pins the three older charts beside the new one and compares their coastlines. |
| End on | She wonders what to do. | Every chart shows the same unbroken shore where the sea should curve inward. |

The reviewer looks for separate evidence of **Action** and **End on**. Give each a moment the reader can point to. Let the next scene handle the walk to the harbor or Ivo’s request.

**Add chapter** appends a chapter with the same number of scene slots. Fill each one. You can choose 1–120 chapters and 1–12 scenes per chapter at creation. If you need a different number of scenes per chapter, start a new plan.

## Exact wording

Find **Exact phrases** under each scene’s **End on** field. Scroll past the last scene for **Must include** and **Must omit**.

![The last scene requires UNSURVEYED while the two chapter rules are blank](images/wording.png)

Use one entry per line. Reserve these fields for text that must survive every revision.

| Field | Scope | Match |
| --- | --- | --- |
| Exact phrases | One scene | Case-sensitive. First appearances must follow the listed order. |
| Must include | Anywhere in the chapter | Case-sensitive, in any order. |
| Must omit | Every scene in the chapter | Case-insensitive substring. For example, `ink` also matches `think`. |

If the chart must bear `UNSURVEYED`, enter that word without quotation marks. Include quote marks only if you want them on the page. For a two-part clue, put `LOW WATER` on the first line and `NORTH PIER` on the second. If the scene mentions NORTH PIER first, repeating it later will not fix the order.

## Plan a novel

For a 72,000-word novel, 24 chapters of 3 scenes each give you about 1,000 words per scene. With 6 scenes per chapter, the same book gives you about 500. Choose the pace you want before creating the plan. A scene that needs a debate, a journey and a discovery may need several slots.

For a secret that spans chapters, map who knows it before you approve the plan. Here’s one way to extend the mapmaker story.

| Chapter | What changes on the page | What the next scene can assume |
| --- | --- | --- |
| 3 | Maren finds her own initials on the back of the gauge. | Maren has seen the initials. Ivo has not. |
| 8 | Ivo watches Maren hide a rubbing of the gauge. | Ivo knows she hid a paper. He cannot read it yet. |
| 12 | Maren unfolds the rubbing and points to her initials. | Both can discuss the initials. |

Put each change in **Action** and carry the relevant knowledge into **At the start** when it matters again. During drafting, use [Memory](memory.md#search-for-a-passage) to check the original disclosure before accepting a payoff. If the reviewer approves an early reveal, you can still [revise the scene](review.md#choose-a-revision).

## Before approval

1. Read the start of each scene against the previous ending. Check travel, elapsed time and who knows what.
2. Read the final scene first. Trace each required discovery backward to the person who made it.
3. Check that no required phrase contains a forbidden string. Remove rules that merely express a preference.
4. Choose **Save plan** and reread **Plan**. **Approve and draft** locks the plan and connections. After that, [revise the current draft](review.md#choose-a-revision) or [branch from an accepted opening](branches.md#choose-the-split).

[Desktop guide](README.md) · [Next → Review and revision](review.md)
