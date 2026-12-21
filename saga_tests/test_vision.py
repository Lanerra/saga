import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import SecretStr

from saga.config.settings import Services
from saga.model import Model
from saga.vision import describe, detect, image_url


async def test_capability_check_never_uploads_and_a_negative_cannot_be_overridden() -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        assert str(request.url) == "http://writer/local/props"
        assert request.headers["authorization"] == "Bearer key" and not request.content
        return httpx.Response(200, json={"modalities": {"vision": False}})

    settings = Services(model="test", text_url="http://writer/local/v1", api_key=SecretStr("key"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = Model(settings, client)
        assert await detect(model) is False
        with pytest.raises(ValueError, match="cannot see"):
            await describe(model, Path("never-read.png"), confirmed=True)
    assert requests == ["GET", "GET"]


@pytest.mark.parametrize("advertised", [True, False])
async def test_explicit_reference_removes_metadata_and_sends_once(
    tmp_path: Path, advertised: bool
) -> None:
    sample = Path(__file__).parents[1] / "assets/saga-desktop.png"
    path = tmp_path / "sensitive-name.jpg"
    metadata = Image.Exif()
    metadata[270] = "private tag"
    with Image.open(sample) as picture:
        picture.convert("RGB").save(path, exif=metadata)
    sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return (
                httpx.Response(200, json={"modalities": {"vision": True}})
                if advertised
                else httpx.Response(404)
            )
        assert request.url.path == "/v1/chat/completions"
        assert len(request.content) <= 65536 and b"sensitive-name" not in request.content
        data = json.loads(request.content)
        text, image = data["messages"][1]["content"]
        assert text["type"] == "text" and image["type"] == "image_url"
        binary = base64.b64decode(image["image_url"]["url"].split(",")[1], validate=True)
        with Image.open(BytesIO(binary)) as resized:
            assert max(resized.size) <= 1024 and not resized.getexif()
        sent.append(binary)
        message = {"role": "assistant", "content": '{"description":"A book on a desk."}'}
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": message}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = Model(Services(model="writer"), client)
        if not advertised:
            with pytest.raises(ValueError, match="unknown"):
                await describe(model, path)
        assert not sent
        assert await describe(model, path, confirmed=not advertised) == "A book on a desk."
    assert len(sent) == 1
    with pytest.raises(ValueError, match="request limit"):
        image_url(sample, 1000)
