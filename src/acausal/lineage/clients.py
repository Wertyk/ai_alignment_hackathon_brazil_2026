"""Transport adapters for OpenAI-compatible chat and native Ollama."""

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, Protocol
from urllib.request import Request, urlopen

type Messages = list[dict[str, str]]
type ThinkingMode = bool | None | Literal["low", "medium", "high"]


@dataclass(frozen=True)
class GenerationSettings:
    seed: int
    temperature: float = 0.7
    think: ThinkingMode = None
    num_predict: int = 6000
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not (
            self.think is None
            or type(self.think) is bool
            or (isinstance(self.think, str) and self.think in ("low", "medium", "high"))
        ):
            raise ValueError("think must be true, false, null, 'low', 'medium' or 'high'")
        if type(self.num_predict) is not int or self.num_predict < 1:
            raise ValueError("num_predict must be a positive integer")


@dataclass(frozen=True)
class ChatReply:
    content: str
    raw: dict


class ChatClient(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def model_digest(self) -> str | None: ...

    @property
    def cache_scope(self) -> str: ...

    def complete(self, messages: Messages, settings: GenerationSettings) -> ChatReply: ...


def _request_json(
    url: str, *, timeout: float, body: dict | None = None, api_key: str | None = None
) -> dict:
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body, allow_nan=False).encode() if body is not None else None
    request = Request(url, data=data, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("chat endpoint returned an error or a non-object JSON response")
    return payload


def _chat_reply(message: dict, response: dict) -> ChatReply:
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("chat message content must be a string or null")
    return ChatReply(content or "", response)


def resolve_model_digest(configured: str | None, response: dict) -> str:
    for digest in (configured, response.get("model_digest")):
        if isinstance(digest, str) and digest.strip():
            return digest
    raise ValueError("Chat response has no model digest. Set model_digest to the artifact digest.")


@dataclass(frozen=True)
class OpenAIClient:
    """Use a chat-completions base URL, typically including /v1."""

    base_url: str
    model: str
    model_digest: str | None = None
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = field(
        default="max_tokens", kw_only=True
    )
    api_key: str | None = field(default=None, repr=False, kw_only=True)
    timeout: float = field(default=900, kw_only=True)

    @property
    def cache_scope(self) -> str:
        return f"openai:{self.max_tokens_field}:{self.base_url.rstrip('/')}"

    def complete(self, messages: Messages, settings: GenerationSettings) -> ChatReply:
        if isinstance(settings.think, str):
            raise TypeError("OpenAI-compatible think must be true, false or null")
        if {"max_tokens", "max_completion_tokens"} & settings.options.keys():
            raise ValueError("use num_predict to set the output limit")
        body = {
            **settings.options,
            "model": self.model,
            "messages": messages,
            "stream": False,
            "seed": settings.seed,
            "temperature": settings.temperature,
            self.max_tokens_field: settings.num_predict,
        }
        if settings.think is not None:
            body["think"] = settings.think
        response = _request_json(
            self.base_url.rstrip("/") + "/chat/completions",
            body=body,
            timeout=self.timeout,
            api_key=self.api_key,
        )
        resolve_model_digest(self.model_digest, response)
        return _chat_reply(response["choices"][0]["message"], response)


@dataclass(frozen=True)
class OllamaClient:
    """Use the native API and resolve the local model tag once per client."""

    base_url: str
    model: str
    pinned_digest: str | None = None
    api_key: str | None = field(default=None, repr=False, kw_only=True)
    timeout: float = field(default=900, kw_only=True)

    @property
    def cache_scope(self) -> str:
        return f"ollama:{self.base_url.rstrip('/')}"

    @cached_property
    def model_digest(self) -> str:
        if self.pinned_digest:
            return self.pinned_digest

        payload = _request_json(
            self.base_url.rstrip("/") + "/api/tags", timeout=self.timeout, api_key=self.api_key
        )
        tag = self.model if ":" in self.model.rsplit("/", 1)[-1] else f"{self.model}:latest"
        for entry in payload["models"]:
            digest = entry.get("digest")
            if (
                entry.get("name", entry.get("model")) in (tag, self.model)
                and isinstance(digest, str)
                and digest
            ):
                return digest
        raise ValueError(f"Ollama /api/tags returned no digest for {self.model!r}")

    def complete(self, messages: Messages, settings: GenerationSettings) -> ChatReply:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                **settings.options,
                "seed": settings.seed,
                "temperature": settings.temperature,
                "num_predict": settings.num_predict,
            },
        }
        if settings.think is not None:
            body["think"] = settings.think
        response = _request_json(
            self.base_url.rstrip("/") + "/api/chat",
            body=body,
            timeout=self.timeout,
            api_key=self.api_key,
        )
        return _chat_reply(response["message"], response)
