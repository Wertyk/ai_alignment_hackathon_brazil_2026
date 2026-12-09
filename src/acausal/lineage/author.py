"""Prompt a chat model, validate its bot source and record every response."""

import logging
import re
from collections.abc import Mapping
from dataclasses import asdict
from functools import partial
from pathlib import Path

from acausal.arena import RejectedSource, validate_source
from acausal.data import Generation

from .cache import ResponseCache, json_digest
from .clients import ChatClient, GenerationSettings, resolve_model_digest
from .prompts import PROMPT_VERSION, PromptCondition, build_prompt, build_retry

_LOG = logging.getLogger(__name__)
_FENCED_BLOCK = re.compile(
    r"^[ \t]*(?P<fence>(?P<mark>[`~])(?P=mark){2,})(?P<language>[^\r\n`~]*)\r?\n"
    r"(?P<code>.*?)"
    r"^[ \t]*(?P=fence)(?P=mark)*[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
_DECISION = re.compile(r"^[ \t]*def[ \t]+decide\b", re.MULTILINE)


def _extract_source(content: str) -> str:
    source = None
    for block in _FENCED_BLOCK.finditer(content):
        if block["language"].strip().casefold() in {"", "py", "python"} and _DECISION.search(
            block["code"]
        ):
            source = block["code"]
    if source is None:
        raise RejectedSource("no fenced Python code block containing def decide")
    return source


class Author:
    def __init__(
        self,
        client: ChatClient,
        *,
        cache_dir: str | Path = ".llm-cache",
        max_retries: int = 3,
    ):
        if type(max_retries) is not int or not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be an integer in 0..3")
        self.client = client
        self.cache = ResponseCache(cache_dir)
        self.max_retries = max_retries

    def generate(
        self,
        condition: PromptCondition,
        settings: GenerationSettings,
        *,
        parent_source: str | None = None,
        scores: Mapping[str, object] | None = None,
    ) -> Generation:
        """Return a generation ready to be written with acausal.data.write_lineages."""
        prompt = build_prompt(condition, parent_source=parent_source, scores=scores)
        model_digest = self.client.model_digest
        metadata = {
            "status": "invalid",
            "prompt_version": PROMPT_VERSION,
            "model": self.client.model,
            "model_digest": model_digest,
            "settings": asdict(settings),
            "attempts": [],
        }
        identity = {
            "endpoint": self.client.cache_scope,
            "prompt_version": PROMPT_VERSION,
            "model": metadata["model"],
            "model_digest": model_digest,
            "settings": metadata["settings"],
        }
        message = prompt
        for attempt in range(1, self.max_retries + 2):
            messages = [{"role": "user", "content": message}]
            cache_digest = json_digest({**identity, "messages": messages})
            reply, hit = self.cache.get_or_create(
                cache_digest, partial(self.client.complete, messages, settings)
            )
            metadata["model_digest"] = resolve_model_digest(model_digest, reply.raw)
            attempt_record = {
                "attempt": attempt,
                "messages": messages,
                "prompt_sha256": json_digest(messages),
                "cache_digest": cache_digest,
                "cache_hit": hit,
                "raw_response": reply.raw,
                "rejection": None,
            }
            metadata["attempts"].append(attempt_record)
            try:
                if reply.raw.get("done_reason") == "length" and not reply.content.strip():
                    raise RejectedSource(
                        "output truncated at the length limit (done_reason=length)"
                    )
                source = _extract_source(reply.content)
                validate_source(source)
            except RejectedSource as error:
                reason = str(error)
                _LOG.warning("Bot author attempt %d rejected: %s", attempt, reason)
                attempt_record["rejection"] = reason
                message = build_retry(prompt, attempt, reason)
            else:
                metadata["status"] = "valid"
                return Generation(source, metadata)

        return Generation(None, metadata)
