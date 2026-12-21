# Configure the CLI

[CLI guide](README.md) · [Plan a book](planning.md) · [Recovery](recovery.md)

## Get the command

The Linux installer provides `~/.local/bin/saga`. If your shell cannot find `saga`, use that full path or add `~/.local/bin` to your PATH. On Linux or macOS, you can also run the CLI from a source checkout using [uv](https://docs.astral.sh/uv/). On a Mac, install uv with `brew install uv` and keep projects on a local APFS volume. No graphical session is required. From the repository root run the following.

```bash
uv sync --locked --python 3.12 --no-dev
source .venv/bin/activate
saga --help
```

## Set up the services

Download [saga.env.example](../../saga.env.example) or use the copy in your checkout. Create a private configuration file in the directory where you run commands.

```bash
cp -n saga.env.example saga.env
chmod 600 saga.env
```

Edit `saga.env`. SAGA reads this file from the **current working directory** even when `-p` points elsewhere. Exported `SAGA_` variables take precedence. The CLI uses its own configuration, separate from saved desktop preferences.

| Setting | What to supply |
| --- | --- |
| `SAGA_MODEL` | Exact served name of a writing model with JSON Schema support. |
| `SAGA_TEXT_URL` | OpenAI-compatible base address, e.g. `http://127.0.0.1:8080/v1`. SAGA appends `/chat/completions`. |
| `SAGA_API_KEY` | Writer key, if required. Keep it out of the URL. |
| `SAGA_NEO4J_URI` | Direct Bolt address, e.g. `bolt://127.0.0.1:7687`. |
| `SAGA_NEO4J_DATABASE` | A dedicated empty database for each new book or branch. Defaults to `neo4j`. |
| `SAGA_NEO4J_USER`, `SAGA_NEO4J_PASSWORD` | Database credentials. The user defaults to `neo4j`. Supply the password. |

Generating a proposal needs only the writer. Approval, drafting and acceptance also need Neo4j. The project tests use Neo4j 2026.10.2. Keep the configuration private. Story text goes to the model services you select.

## Optional semantic search

Before approval, set all three values below to match your embedding server, embedding model and actual vector size. Leave them unset for graph and literal search alone.

```dotenv
SAGA_EMBEDDING_URL=http://127.0.0.1:11434
SAGA_EMBEDDING_MODEL=qwen3-embedding:0.6b
SAGA_DIMENSIONS=1024
```

For Ollama, use the server root. For an OpenAI-compatible server, use its base address ending in `/v1`. Set `SAGA_EMBEDDING_KEY` if required.

`SAGA_EMBEDDING_PROTOCOL` defaults to `auto`. It selects OpenAI-compatible requests for addresses ending in `/v1` and Ollama otherwise. For a custom proxy, set `ollama` or `openai` explicitly before approval. For example, use `SAGA_EMBEDDING_PROTOCOL=ollama` if your Ollama proxy address ends in `/v1`.

Automatic mode preserves an existing book’s approved Ollama connection. Keep the same protocol, model names, addresses, database and embedding dimensions after approval. Keys, temperatures and limits can change.

## Generation controls

| Setting | Default | Use |
| --- | --- | --- |
| `SAGA_MAX_TOKENS` | 65536 | Per-reply allowance. Reasoning can share this budget. Leave room for the prompt in the server’s context window. |
| `SAGA_TIMEOUT_SECONDS` | 0 | No writing deadline. Set a positive value for a deadline per model request. Ctrl+C interrupts work. |
| `SAGA_MAX_REQUEST_BYTES` | 65536 | Input size, including JSON schema. |
| `SAGA_PLANNING_TEMPERATURE` | 0.3 | Proposal generation. |
| `SAGA_PROSE_TEMPERATURE` | 0.8 | Drafts and rewrites. |
| `SAGA_REVIEW_TEMPERATURE` | 0.3 | Review and recording events. |

Older files keep their saved values. Set `SAGA_MAX_TOKENS=65536` and `SAGA_TIMEOUT_SECONDS=0` to adopt the new defaults. With zero, connections still have a 30-second limit and embeddings a five-minute limit. [Diagnose request failures](recovery.md#model-requests) before changing multiple settings.

[CLI guide](README.md) · [Next → Plan a book](planning.md)
