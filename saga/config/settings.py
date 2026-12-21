"""Explicit settings for one invocation. Importing this module performs no I/O."""

import json
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..story import Name, checksum

EmbeddingProtocol = Literal["auto", "ollama", "openai"]


def openai_compatible(url: str | None, protocol: EmbeddingProtocol = "auto") -> bool:
    if not url:
        return False
    if protocol != "auto":
        return protocol == "openai"
    return urlsplit(url).path.rstrip("/").endswith("/v1")


class Services(BaseModel):
    """Explicit service values, independent of the launching directory and shell."""

    model_config = ConfigDict(
        frozen=True, hide_input_in_errors=True, allow_inf_nan=False, extra="forbid"
    )

    model: Name
    text_url: str = "http://127.0.0.1:8080/v1"
    api_key: SecretStr = SecretStr("")
    timeout_seconds: float = Field(default=0, ge=0)
    max_tokens: int = Field(default=65_536, gt=0)
    max_request_bytes: int = Field(default=65536, gt=0)
    planning_temperature: float = Field(default=0.3, ge=0)
    prose_temperature: float = Field(default=0.8, ge=0)
    review_temperature: float = Field(default=0.3, ge=0)
    neo4j_uri: str | None = None
    neo4j_user: Name = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: Name = "neo4j"
    embedding_url: str | None = None
    embedding_protocol: EmbeddingProtocol = "auto"
    embedding_model: Name | None = None
    embedding_key: SecretStr = SecretStr("")
    dimensions: int = Field(default=0, ge=0, le=4096)

    @field_validator("text_url", "embedding_url", "neo4j_uri")
    @classmethod
    def clean_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = urlsplit(value)
        if not parts.hostname or parts.username is not None or parts.query or parts.fragment:
            raise ValueError("Use a service address without credentials, query or fragment")
        if parts.port == 0:
            raise ValueError("Invalid service port")
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_services(self) -> Self:
        for url in (self.text_url, self.embedding_url):
            if url and urlsplit(url).scheme not in ("http", "https"):
                raise ValueError("Model endpoints require HTTP or HTTPS")
        if self.neo4j_uri and urlsplit(self.neo4j_uri).scheme not in ("bolt", "bolt+s", "bolt+ssc"):
            raise ValueError("Select a direct Bolt URI for the dedicated database")
        embedding = (self.embedding_url, self.embedding_model, self.dimensions)
        if any(embedding) and not all(embedding):
            raise ValueError("Set embedding URL, model and dimensions together")
        return self

    @property
    def openai_embeddings(self) -> bool:
        return openai_compatible(self.embedding_url, self.embedding_protocol)

    @property
    def embedding_timeout_seconds(self) -> float:
        return self.timeout_seconds or 300.0

    @property
    def binding(self) -> str:
        """Secrets can rotate independently of the model and database identity."""
        endpoints = [
            self.text_url,
            self.model,
            self.neo4j_uri,
            self.neo4j_database,
            self.embedding_url,
            self.embedding_model,
            self.dimensions,
        ]
        # Preserve the original identity for every Ollama book, including proxied URLs.
        if self.openai_embeddings:
            endpoints.append("openai")
        return checksum(json.dumps(endpoints).encode())

    def for_book(self, binding: str) -> Self | None:
        """Resolve an automatic choice against the approved identity before sending text."""
        if self.binding == binding:
            return self
        if self.embedding_protocol == "auto" and self.openai_embeddings:
            ollama = self.model_copy(update={"embedding_protocol": "ollama"})
            if ollama.binding == binding:
                return ollama
        return None


class Settings(BaseSettings, Services):
    model_config = SettingsConfigDict(
        env_prefix="SAGA_",
        env_file="saga.env",
        frozen=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
        extra="forbid",
    )
