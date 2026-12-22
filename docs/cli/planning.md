# Plan a book

[CLI guide](README.md) · [Service settings](setup.md) · [Draft and revise](writing.md)

## Create a proposal

Use a new path for `bootstrap`. It generates an editable `book.json` and stops before approval. Skip this step if you [copied the sample](README.md#try-the-example-offline).

```bash
saga bootstrap -p harbor --chapters 2 --scenes 2 --words 1600 "A mapmaker loses the ocean. Write in first person, past tense."
saga status -p harbor
```

For a longer premise, use `-` as the premise and supply standard input, for example `saga bootstrap -p another-book - < premise.txt`. Include voice and style in the premise. The maximum is 16,000 characters.

| Option for `bootstrap` or `quick` | Default | Effect |
| --- | --- | --- |
| `--chapters` | 3 | Number of chapters, 1–120. |
| `--scenes` | 3 | Scenes per chapter, 1–12. Every chapter uses the same count. |
| `--words` | 650 per scene | Word target for the entire book, up to 1,000,000. Allow at least one word per scene. |
| `--characters` | Off | Character target for the entire book, up to 1,000,000. Allow at least one character per scene. |
| `--revisions` | 1 | Automatic repair passes, 0–5. Zero leaves manual revision available. |
| `--strict` | Off | Require a clear review before acceptance. [Compare review modes](writing.md#accept-and-continue). |

## Character targets

For Japanese, Chinese or Thai, try a character target and request the language in your premise.

```bash
saga bootstrap -p kagi --chapters 2 --scenes 2 --characters 4000 "日本語で書いてください。美咲は駅で太郎に鍵を渡す。"
saga status -p kagi
```

Both `bootstrap` and `quick` accept either `--characters` or `--words`. Here the first scene gets about 1,000 characters. Progress counts punctuation and skips whitespace. Existing word targets stay in words.

## Interactive planning

```bash
saga chat --premise "A mapmaker loses the ocean."
saga chat -p dry-atlas "What could make the decision harder?"
saga chat -p dry-atlas
```

Use the first command to develop a premise and style before [bootstrap](#create-a-proposal). Copy the result into your premise. A single question previews suggestions without writing. Omit the question to keep talking. A blank question ends the session.

Try *Move the discovery of the handprint to chapter two and update the affected scenes.* Review the numbered changes. Enter numbers separated by spaces to save those edits together, or press Enter to skip. Use [undo](#names-and-edit-history) to reverse a save. The writer receives the current form or proposal and up to four recent exchanges. You control names, chapter count, new entries and exact phrases. Approved books switch to [read-only questions](library.md#ask-the-writer).

## Names and edit history

These commands run offline. Generate one suggestion at a time with `saga inspire person`, `saga inspire place` or `saga inspire thing`.

```bash
saga rename -p dry-atlas Maren Nia
saga rename -p dry-atlas Maren Nia --apply
saga undo -p dry-atlas
saga redo -p dry-atlas
```

The first command previews linked names and text, including wording rules. Review the output before applying all matches. Matching is case-sensitive and respects whole catalog names. In `美咲は`, SAGA matches `美咲` even without a space. It prefers the longest listed name at each position and skips single kanji next to other kanji. Check ambiguous matches and aliases manually. Previously accepted chapters keep their original links. Renames require an unapproved plan without a copied opening.

SAGA retains up to 20 previous saves in `plan-history.json` alongside the proposal. Keep this file private. Undo and redo operate on SAGA saves. Saving a new edit clears redo, and editing `book.json` externally can invalidate history. Approval locks the plan.

## Describe a reference

```bash
saga vision
saga vision workshop.png
```

The first command checks the configured writer’s `/props` endpoint for vision support. The second sends a resized JPEG copy of a local still PNG or JPEG to the writer and prints a description. Only use a server you trust. Source limits are 32 MiB and 32 megapixels. The [request limit](setup.md) includes the encoded image.

If detection returns `unknown` and you know the model supports images, run `saga vision --confirm-vision workshop.png`. An explicit negative blocks uploads. Review the printed text and copy relevant details into the premise, `outline.setting` or an entity description. The command leaves book files untouched.

## Book fields

Edit the unapproved `book.json` in a text editor. The remaining examples use [dry-atlas](../examples/the-dry-atlas.json). Substitute `harbor` if you generated your own. Dots below show nesting, so `outline.style` means the `style` field inside `outline`.

| Field | How to refine it |
| --- | --- |
| `premise` | State the central conflict and any binding ending. Remove contradictions when revising the plan. |
| `outline.title`, `outline.style`, `outline.setting` | Name the book, specify voice, viewpoint and tense, then describe the world at the opening. |
| `target_words` | Numeric target for the whole book in the selected unit. Later scene budgets can adjust by up to 25%. |
| `length_unit` | Use `"words"` (default when omitted) or `"characters"`. Set `target_words` to the desired number in that unit. |
| `scenes_per_chapter` | Match the length of every chapter’s `scenes` array. |
| `quality`, `revision_limit` | Use `"author"` or `"strict"` and a number from 0 to 5. |
| `outline.chapters` | Arrange chapters in story order. Each needs a `title` and a `scenes` array. |

## Catalog and viewpoints

Each entry in `outline.entities` has a distinct `name`, a `kind` of `character`, `place` or `object`, and a `description`. Include a character and a place. Describe starting knowledge so a later discovery stays a surprise.

List permitted narrators in `outline.viewpoints`. For example, `["Maren"]` lets Ivo speak while Maren narrates. If you rename an entity, update references throughout the plan, including the viewpoint list and scene fields.

## Scenes and wording

Here is the last scene in the sample. The reviewer checks the action and the final beat separately.

```json
{
  "viewpoint": "Maren",
  "place": "workshop",
  "start": "Ivo waits at the workshop door as the noon bell begins.",
  "action": "Maren marks only the depth she measured and writes UNSURVEYED across the old channel.",
  "turn": "Ivo lifts the harbor chart and holds the blank channel to the light.",
  "phrases_in_order": ["UNSURVEYED"]
}
```

Use an approved narrator and exact catalog place. Put existing circumstances in `start`, give a named actor the `action` and reserve the last image for `turn`.

* **Scene** — `phrases_in_order` lists case-sensitive strings by first appearance. With `["LOW WATER", "NORTH PIER"]`, the first LOW WATER must precede the first NORTH PIER.
* **Chapter** — `required_phrases` lists case-sensitive strings that may occur in any scene. `forbidden_phrases` blocks case-insensitive substrings throughout the chapter. For example, `ink` also matches `think`.

Add these optional arrays yourself. Include quotation marks in the strings only if they must appear in the prose.

## Validate the plan

```bash
saga status -p dry-atlas
```

Correct invalid references, counts or conflicting phrases and check again. Once the plan is approved, leave the file intact. A [branch](library.md#branch-a-book) permits fewer changes because the opening has already been written.

[CLI guide](README.md) · [Next → Approve and draft](writing.md#approve-once)
