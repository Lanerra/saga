# Draft and revise

[CLI guide](README.md) · [Plan fields](planning.md) · [Resume an interrupted run](recovery.md)

## Approve once

Check the [proposal](planning.md#validate-the-plan) and [service settings](setup.md) first. This command approves the book, locks the plan and connections, then holds the first reviewed chapter for your decision.

```bash
saga generate -p dry-atlas --from-candidate --preview
```

Omit `--from-candidate` on subsequent runs. If you want to read each chapter before automatic repairs or acceptance, keep using `--preview`.

## Inspect a draft

```bash
saga status -p dry-atlas --draft --explain
```

Read the numbered scene paragraphs, then check the evidence for each action and ending. A zero means the reviewer found no supporting paragraph. A valid number can point to the wrong speaker. Compare the last paragraph of one scene with the first of the next for repeated events or missing transitions.

For example, *I wondered whether Ivo would ask* leaves the request unspoken. If the plan requires Ivo to ask, give him the line. If the scene already proves it, decide whether to keep the disputed finding.

## Revise one scene

Choose one of the following per pass. Number scenes from 1 within the held chapter.

**Preserve the scene and give targeted direction.** The writer receives the existing prose and your instructions.

```bash
saga revise -p dry-atlas --scene 2 "Let Ivo ask in direct speech. Keep Maren silent and end on the wet handprint."
```

**Start over from the approved plan.** The writer receives your direction without the rejected version of the scene.

```bash
saga revise -p dry-atlas --scene 2 --redraft "Begin at the tide gauge. Maren stays silent."
```

For either mode, use `-` in place of the direction to read up to 2,000 characters from standard input.

**Make an exact edit.** Replace the example strings with words from your scene. The first string must occur exactly once. This skips the rewrite but still runs review.

```bash
saga revise -p dry-atlas --scene 2 --replace "left hand" "right hand"
```

Other scenes stay intact. SAGA reviews the whole chapter again and pauses. Repeat `saga status -p dry-atlas --draft --explain` to compare removed lines (`-`) and replacements (`+`).

## Accept and continue

```bash
saga accept -p dry-atlas
saga status -p dry-atlas
```

Acceptance keeps the held text and records events and cited facts. Wait for the accepted count to increase. In **author** mode you may accept disputed model findings and keep them on record. In **strict** mode every finding must be resolved. Both enforce [exact wording](planning.md#scenes-and-wording). Check apparent narration shifts yourself, including warnings about repeated “I” in third-person prose.

Choose one way to continue.

| Command | Behavior |
| --- | --- |
| `saga generate -p dry-atlas --preview` | Pause at the next review. Inspect, revise or accept as above. |
| `saga generate -p dry-atlas --limit 1` | Process one chapter with automatic acceptance if eligible. |
| `saga generate -p dry-atlas` | Continue to the end or until a decision or error stops the run. |

Use either `--limit` or `--preview`. In automatic runs, author mode repairs exact wording and pauses for blocking concerns. Suggestions alone can pass. Strict mode attempts repairs for all findings. Passes stop at the configured limit, when text stays unchanged or when the number of remaining repairs stops decreasing.

Once all chapters are accepted, [export the manuscript](library.md#export-a-manuscript).

## Run a new story automatically

Use `quick` only when you are ready to skip plan editing. Choose a fresh directory and **its own empty graph**. It proposes, approves, drafts and exports unless blocked. It accepts the same [planning options](planning.md#create-a-proposal) as `bootstrap`.

```bash
saga quick -p station --chapters 1 --scenes 1 --words 460 "A passenger claims the last item in the station lost-and-found. First person, past tense."
```

If interrupted, [check the saved state](recovery.md) and continue from the last saved step.

[CLI guide](README.md) · [Next → Search, branch and export](library.md)
