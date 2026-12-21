"""Check provider capabilities with small, story-free requests."""

from typing import Literal

import httpx
from pydantic import SecretStr

from ..config.settings import EmbeddingProtocol, Services, openai_compatible
from ..content import decode
from ..model import Embedding, Envelope, Model, embedding_request, embedding_vectors
from ..story import Name, Record, check_embedding


class ChatModel(Envelope):
    id: Name


class ChatCatalog(Envelope):
    data: list[ChatModel]


class OllamaModel(Envelope):
    name: Name


class OllamaCatalog(Envelope):
    models: list[OllamaModel]


class Readiness(Record):
    status: Literal["ready"]


async def available(
    client: httpx.AsyncClient,
    url: str,
    key: SecretStr,
    *,
    embeddings: bool = False,
    protocol: EmbeddingProtocol = "auto",
) -> list[str]:
    base = Services(model="discovery", text_url=url).text_url
    headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
    ollama = embeddings and not openai_compatible(base, protocol)
    response = await client.get(
        base + ("/api/tags" if ollama else "/models"),
        headers=headers,
        timeout=12,
    )
    response.raise_for_status()
    if ollama:
        return [item.name for item in decode(OllamaCatalog, response.content).models]
    return [item.id for item in decode(ChatCatalog, response.content).data]


async def check_writer(client: httpx.AsyncClient, writer: Services) -> Services:
    await Model(writer, client).structured(
        "Report readiness as a single object with the requested status.",
        Readiness,
        Readiness.model_json_schema(),
    )
    return writer


async def check_embeddings(
    client: httpx.AsyncClient,
    writer: Services,
    url: str,
    name: str,
    key: SecretStr,
    *,
    protocol: EmbeddingProtocol = "auto",
) -> Services:
    base = Services(model=name, text_url=url).text_url
    openai = openai_compatible(base, protocol)
    if openai:
        endpoint, payload = embedding_request(base, name, ["A quiet harbor."], openai=True)
    else:
        endpoint, payload = base + "/api/embeddings", {"model": name, "prompt": "A quiet harbor."}
    response = await client.post(
        endpoint,
        json=payload,
        headers={"Authorization": f"Bearer {key.get_secret_value()}"} if key else {},
        timeout=httpx.Timeout(30, read=writer.embedding_timeout_seconds),
    )
    response.raise_for_status()
    if openai:
        [vector] = embedding_vectors(response.content, 1, openai=True)
    else:
        vector = decode(Embedding, response.content).embedding
    check_embedding(vector, len(vector))
    settings = Services.model_validate(
        {
            **writer.model_dump(),
            "embedding_url": base,
            "embedding_protocol": protocol,
            "embedding_model": name,
            "embedding_key": key,
            "dimensions": len(vector),
        }
    )
    await Model(settings, client).embed_passages(["A quiet harbor.", "A distant sail."])
    return settings
