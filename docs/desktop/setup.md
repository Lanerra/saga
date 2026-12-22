# Setup and model settings

[Desktop guide](README.md) · [First story](first-story.md) · [Connection problems](troubleshooting.md#model-requests)

Set up SAGA on [Linux](../../README.md#install-the-linux-desktop) or [macOS](../../README.md#run-the-macos-desktop) and start a writing model on your chosen server. On a Mac, launch `./start-mac.sh` from Terminal while signed in to the graphical desktop. You can choose **Work offline** to [explore the sample](first-story.md#open-the-sample-plan) first.

## Connect the writer

Open **Settings** at the bottom of the left sidebar. On the first page, choose the provider and check the address against the server you started. These are SAGA’s presets for a server on the same machine.

| Provider | Writing address |
| --- | --- |
| Ollama | `http://127.0.0.1:11434/v1` |
| LM Studio | `http://127.0.0.1:1234/v1` |
| llama.cpp | `http://127.0.0.1:8080/v1` |
| Custom OpenAI-compatible | Enter the chat API base URL. SAGA appends `/chat/completions`. |

![Writer address, optional key, model name and Find models](images/writer.png)

The model name shown here is an example. Use the name your server supplies.

1. Enter the API key if your server needs one. Set the address first. Editing it clears the key and model selection.
2. Choose **Find models**, then select a writer. If the server has no model list, enter its exact served model name.
3. Choose **Test and continue**. SAGA asks for a small structured answer without sending any story text. A model that chats successfully may still fail this test if the server cannot follow a JSON Schema.
4. Choose storage and search below, then **Check and save**.

Your story goes to the model services you choose. Use local services to keep the text on your machine. Keep your settings files private.

## Choose story memory

**For a first book**, leave both optional checkboxes clear. SAGA manages a private Neo4j graph for each book. Character tracking and phrase search work without an embedding model.

**For search by meaning**, select **Enable embeddings** before approving the book. For Ollama, enter its base address, such as `http://127.0.0.1:11434`, without `/v1` or `/api`. For an OpenAI-compatible server, enter its base address ending in `/v1`, and its API key if it needs one. Select an embedding model such as `qwen3-embedding:0.6b` if available. SAGA tests individual and batch requests and measures the vector size. Keep the service available when writing that book. See [how searches work](memory.md#search-for-a-passage).

Leave **Protocol** on **Automatic** for the addresses above. If a proxy uses a different path, select **Ollama** or **OpenAI-compatible** before clicking **Find models**. Existing books keep their approved protocol.

![Embedding settings on the story memory page](images/embeddings.png)

**For an existing Neo4j installation**, choose **Use my own Neo4j server** and supply a direct Bolt address, database, user and password. Reserve a dedicated empty database for each new book and branch. A successful connection test does not guarantee the database is empty. Never clear an existing story to make room.

## Tune a reasoning model

On the writing model page, check **Advanced generation settings** below the model name. Scroll down to see all six fields. Change one setting at a time. Test a single chapter before choosing **Write remaining**.

| Setting | Default | When to adjust it |
| --- | --- | --- |
| Output limit (tokens) | 65,536 | Reasoning may share this budget with the answer. If the server rejects the size, lower it to leave room for the prompt. |
| Timeout (seconds) | No limit | Enter a positive value for a deadline per request. Enter `0` to wait for the writer until it finishes or you press **Stop**. |
| Request limit (bytes) | 65,536 | Counts the prompt and JSON schema sent to the model. Increase only if the server can handle the larger input. |
| Planning temperature | 0.3 | Try a lower value if repeated plans vary too much. |
| Writing temperature | 0.8 | Lower it for more consistent phrasing or raise it for variation during drafting and revisions. |
| Review temperature | 0.3 | Affects review and event recording. Always check the [cited text](review.md#read-the-evidence). |

<details>
<summary>Show the advanced controls and their defaults</summary>

![Three temperature fields, request and output limits, timeout and reset button](images/generation.png)

</details>

The output limit is a ceiling. **Total length** in the story plan controls the writing target. A high output limit cannot expand your server’s context window. If your server exposes separate reasoning and final answer fields, keep internal notes out of the final prose.

With no writing deadline, SAGA still limits connection attempts to 30 seconds and embedding requests to five minutes by default. A server or proxy can impose its own deadline.

## Update an existing setup

Use **Back** on the second page to adjust the writer. **Stop** cancels an active check. To leave saved preferences alone, cancel setup before **Check and save**.

Updates preserve saved preferences. If you still see **8192** or **300**, select **Reset output and timeout**, then test and save. This leaves temperatures and the request limit alone.

Approved books keep their writer, service addresses, database and embedding configuration. With matching connections you can change keys, temperatures and limits. Changing the default model affects new work. If an older book cannot connect, [restore its original services](troubleshooting.md#approved-books).

[Desktop guide](README.md) · [Next → Your first story](first-story.md)
