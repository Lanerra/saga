import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from saga.config.settings import Services


async def test_discover_and_check_real_request_shapes_with_separate_keys() -> None:
    from saga.desktop.connections import available, check_embeddings, check_writer

    writer = Services(model="writer", api_key=SecretStr("chat"), text_url="http://writer/v1")

    def respond(req: httpx.Request) -> httpx.Response:
        assert req.headers["authorization"] == (
            "Bearer chat" if req.url.host == "writer" else "Bearer memory"
        )
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "writer", "object": "model"}]})
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen:0.6b"}]})
        data = json.loads(req.content)
        if req.url.path == "/v1/chat/completions":
            assert data["response_format"]["type"] == "json_schema" and data["model"] == "writer"
            assert data["max_tokens"] == 65_536
            assert req.extensions["timeout"]["read"] is None
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": '{"status":"ready"}'},
                        }
                    ]
                },
            )
        assert data["model"] == "qwen:0.6b"
        assert req.extensions["timeout"]["read"] == 300
        if req.url.path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": [1.0, 0.0, -1.0]})
        assert req.url.path == "/api/embed" and data["truncate"] is False
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0, -1.0] for t in data["input"]]})

    key = SecretStr("memory")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        assert await available(client, writer.text_url, writer.api_key) == ["writer"]
        assert await available(client, "http://embed", key, embeddings=True) == ["qwen:0.6b"]
        assert await check_writer(client, writer) == writer
        checked = await check_embeddings(client, writer, "http://embed", "qwen:0.6b", key)
    assert checked.dimensions == 3 and checked.embedding_key == key
    assert checked.model == "writer" and checked.api_key == writer.api_key


async def test_discover_and_check_openai_compatible_embeddings() -> None:
    from saga.desktop.connections import available, check_embeddings

    writer = Services(model="writer", text_url="http://writer/v1")

    def respond(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "embed" and req.headers["authorization"] == "Bearer memory"
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen3-Embedding-0.6B"}]})
        assert req.url.path == "/v1/embeddings"
        data = json.loads(req.content)
        assert data["model"] == "Qwen3-Embedding-0.6B" and "truncate" not in data
        assert req.extensions["timeout"]["read"] == 300
        vectors = [{"index": i, "embedding": [1.0, 0.0, -1.0]} for i in range(len(data["input"]))]
        return httpx.Response(200, json={"data": vectors})

    key = SecretStr("memory")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        assert await available(client, "http://embed/v1", key, embeddings=True) == [
            "Qwen3-Embedding-0.6B"
        ]
        checked = await check_embeddings(
            client, writer, "http://embed/v1/", "Qwen3-Embedding-0.6B", key
        )
    assert checked.dimensions == 3 and checked.embedding_url == "http://embed/v1"
    assert checked.openai_embeddings and checked.binding != writer.binding


async def test_invalid_connection_and_failed_probe_do_not_save_a_profile() -> None:
    from saga.desktop.connections import available, check_writer

    def invalid(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"status":"wrong"}'},
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(invalid)) as client:
        with pytest.raises(ValueError) as exc:
            await available(client, "http://user:private@host/v1", SecretStr("hidden"))
        assert "private" not in str(exc.value)
        with pytest.raises(ValidationError):
            await check_writer(client, Services(model="writer"))


def test_private_profiles_keep_two_books_bound_to_different_servers(tmp_path: Path) -> None:
    from saga.desktop.profiles import Shelf

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    assert shelf.defaults() is None
    writer = Services(
        model="writer",
        api_key=SecretStr("a$b#é"),
        neo4j_uri="bolt://localhost:7687",
        neo4j_password=SecretStr("local"),
    )
    shelf.save(writer)
    first = shelf.new_path()
    second = shelf.new_path()
    assert first != second and first.parent == shelf.books
    assert not first.exists()
    pinned = shelf.bind(first, writer)
    shelf.save(Services(model="other"))
    fresh = Shelf(tmp_path / "data", tmp_path / "config")
    assert fresh.defaults() == Services(model="other")
    assert fresh.bound(first, writer.binding) == pinned and pinned.services == writer
    assert not pinned.managed
    with pytest.raises(ValueError, match="settings"):
        fresh.bound(second, writer.binding)
    for file in (tmp_path / "config").rglob("*.json"):
        assert file.stat().st_mode & 0o777 == 0o600
    assert not list((tmp_path / "data").rglob("*.json"))


def test_managed_graphs_have_distinct_stable_identities(tmp_path: Path) -> None:
    from saga.desktop.profiles import Shelf

    shelf = Shelf(tmp_path / "data", tmp_path / "config")
    writer = Services(model="writer")
    path = shelf.new_path()
    one = shelf.bind(path, writer)
    other = shelf.bind(shelf.new_path(), writer)
    assert one.managed and one.managed != other.managed
    assert (
        one.services.neo4j_password and one.services.neo4j_password != other.services.neo4j_password
    )
    assert one.services.neo4j_uri and one.services.neo4j_uri.startswith("bolt://127.0.0.1:")
    assert shelf.bound(path, one.services.binding) == one
    assert shelf.bind(path, writer) == one
    assert shelf.bound(path, one.services.binding) == one


def test_managed_profile_uses_new_limits_and_keys_only_for_matching_endpoints(
    tmp_path: Path,
) -> None:
    from saga.desktop.profiles import Shelf

    shelf = Shelf(tmp_path / "data", tmp_path / "settings")
    path = shelf.new_path()
    original = Services(model="writer", api_key=SecretStr("one"))
    saved = shelf.bind(path, original)
    shelf.save(Services(model="writer", api_key=SecretStr("two"), max_tokens=4096))
    bound = shelf.bound(path, saved.services.binding)
    assert (
        bound.managed == saved.managed
        and bound.services.neo4j_password == saved.services.neo4j_password
    )
    assert bound.services.max_tokens == 4096 and bound.services.api_key == SecretStr("two")
    shelf.save(
        Services(
            model="writer", api_key=SecretStr("other"), text_url="https://elsewhere.example/v1"
        )
    )
    other = shelf.bound(path, saved.services.binding)
    assert other.services.text_url == original.text_url
    assert other.services.api_key != SecretStr("other")


async def test_legacy_proxy_preserves_approved_routes_and_profile(tmp_path: Path) -> None:
    from saga.config.settings import Settings
    from saga.desktop.connections import available, check_embeddings
    from saga.desktop.profiles import Shelf
    from saga.model import Model

    url = "https://proxy.test/ollama/v1"
    # The binding of this exact configuration in the Ollama-only release.
    binding = "e26da2da3173b6e8d53bfbf5701c44b2704a91354dcccee0db4ff8e8c11cb6dc"
    Path("saga.env").write_text(
        f"SAGA_MODEL=writer\nSAGA_EMBEDDING_URL={url}\nSAGA_EMBEDDING_MODEL=example\nSAGA_DIMENSIONS=2\n"
    )
    automatic = Settings()
    assert automatic.openai_embeddings and automatic.binding != binding
    original = automatic.for_book(binding)
    assert original and not original.openai_embeddings and original.binding == binding
    assert Settings(embedding_protocol="openai").for_book(binding) is None
    assert Settings(embedding_model="different").for_book(binding) is None
    assert original.for_book(automatic.binding) is None

    shelf = Shelf(tmp_path / "data", tmp_path / "prefs")
    shelf.config.mkdir()
    data = {
        "services": {
            "model": "writer",
            "embedding_url": url,
            "embedding_model": "example",
            "dimensions": 2,
        }
    }
    path = shelf.new_path()
    dest = shelf.profile_path(path)
    dest.parent.mkdir()
    dest.write_text(json.dumps(data))
    (shelf.config / "settings.json").write_text(json.dumps(data))
    defaults = shelf.defaults()
    assert defaults and defaults.embedding_protocol == "ollama"
    shelf.save(automatic)
    pinned = shelf.bound(path, binding).services
    assert pinned.binding == binding and not pinned.openai_embeddings

    paths = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/ollama/v1/api/tags":
            return httpx.Response(200, json={"models": [{"name": "example"}]})
        if request.url.path == "/ollama/v1/api/embeddings":
            return httpx.Response(200, json={"embedding": [1.0, 0.0]})
        assert request.url.path == "/ollama/v1/api/embed"
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        key = SecretStr("")
        assert await available(client, url, key, embeddings=True, protocol="ollama") == ["example"]
        checked = await check_embeddings(
            client, Services(model="writer"), url, "example", key, protocol="ollama"
        )
        assert checked.binding == binding
        assert await Model(original, client).embed("test") == [1.0, 0.0]
        assert await Model(pinned, client).embed_passages(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert paths == [
        "/ollama/v1/api/tags",
        *["/ollama/v1/api/embeddings", "/ollama/v1/api/embed"] * 2,
    ]
