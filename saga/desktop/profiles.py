"""Per-user preferences live outside manuscripts and application installations."""

import json
import os
import secrets
import socket
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import Field, SecretStr

from ..config.settings import Services
from ..content import ContentManager, decode, replace_private
from ..library import database_path
from ..story import Record, checksum


class Profile(Record):
    services: Services
    managed: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")

    @classmethod
    def load(cls, path: Path) -> "Profile":
        profile = decode(cls, path.read_bytes())
        services = profile.services
        if "embedding_protocol" not in services.model_fields_set and services.openai_embeddings:
            services = services.model_copy(update={"embedding_protocol": "ollama"})
            return cls(services=services, managed=profile.managed)
        return profile

    def with_writer(self, settings: Services) -> "Profile":
        graph = self.services
        return Profile(
            managed=self.managed,
            services=settings.model_copy(
                update={
                    "neo4j_uri": graph.neo4j_uri,
                    "neo4j_password": graph.neo4j_password,
                    "neo4j_user": graph.neo4j_user,
                    "neo4j_database": graph.neo4j_database,
                }
            ),
        )

    def save(self, path: Path) -> None:
        data = self.services.model_dump()
        for name, value in data.items():
            if isinstance(value, SecretStr):
                data[name] = value.get_secret_value()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        replace_private(path, json.dumps({"services": data, "managed": self.managed}).encode())


def home(variable: str, fallback: str) -> Path:
    value = Path(os.environ.get(variable, ""))
    return (value if value.is_absolute() else Path.home() / fallback) / "saga"


@dataclass(frozen=True)
class Shelf:
    data: Path
    config: Path

    @classmethod
    def local(cls) -> "Shelf":
        return cls(home("XDG_DATA_HOME", ".local/share"), home("XDG_CONFIG_HOME", ".config"))

    @property
    def books(self) -> Path:
        return self.data / "books"

    def new_path(self) -> Path:
        return self.books / uuid4().hex

    def defaults(self) -> Services | None:
        path = self.config / "settings.json"
        if not path.exists():
            return None
        return Profile.load(path).services

    def save(self, settings: Services) -> None:
        Profile(services=settings).save(self.config / "settings.json")

    def profile_path(self, path: Path) -> Path:
        return self.config / "books" / (checksum(os.fsencode(path.absolute())) + ".json")

    def bind(self, path: Path, settings: Services) -> Profile:
        """Pin the chosen endpoints before approval, including a private Bolt address."""
        files = ContentManager(path)
        dest = self.profile_path(path)
        if files.root.exists() and database_path(files).exists():
            raise ValueError("An approved book already has connection settings.")
        if settings.neo4j_uri:
            result = Profile(services=settings)
        else:
            existing = Profile.load(dest) if dest.exists() else None
            if not existing or not existing.managed:
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                graph = Services(
                    model=settings.model,
                    neo4j_uri=f"bolt://127.0.0.1:{port}",
                    neo4j_password=SecretStr(secrets.token_hex(24)),
                )
                existing = Profile(managed=uuid4().hex, services=graph)
            result = existing.with_writer(settings)
        result.save(dest)
        return result

    def bound(self, path: Path, binding: str) -> Profile:
        dest = self.profile_path(path)
        defaults = self.defaults()
        if dest.exists():
            profile = Profile.load(dest)
            if profile.services.binding == binding:
                if defaults:
                    updated = (
                        profile.with_writer(defaults)
                        if profile.managed
                        else Profile(services=defaults)
                    )
                    if updated.services.binding == binding:
                        return updated
                return profile
        if defaults and defaults.binding == binding:
            return Profile(services=defaults)
        raise ValueError(
            "Restore this book’s original connection settings and graph before continuing."
        )
