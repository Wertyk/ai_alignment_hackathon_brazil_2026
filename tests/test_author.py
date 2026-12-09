import json
import logging
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from acausal.arena import Arena
from acausal.data import Lineage, read_lineages, write_lineages
from acausal.lineage import clients
from acausal.lineage.author import Author
from acausal.lineage.clients import ChatReply, GenerationSettings, OllamaClient, OpenAIClient
from acausal.lineage.prompts import PromptCondition, Verification, build_prompt

REPLIES = json.loads((Path(__file__).parent / "fixtures/author-replies.json").read_text())
SETTINGS = GenerationSettings(seed=19, temperature=0.7)
PARENT = 'def decide(me, opp, sim, rng, ctx):\n    return "D"'
ROOT = Path(__file__).resolve().parents[1]


class RecordedClient:
    model = "recorded-author"
    model_digest = "recorded-digest"
    cache_scope = "recorded-endpoint"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, messages, settings):
        self.requests.append((messages, settings))
        content = next(self.replies)
        return ChatReply(content, {"message": {"content": content}})


def recorded_http(monkeypatch, *replies):
    remaining = iter(replies)
    requests = []

    def urlopen(request, *, timeout):
        requests.append((request, timeout))
        return BytesIO(json.dumps(next(remaining)).encode())

    monkeypatch.setattr(clients, "urlopen", urlopen)
    return requests


@pytest.mark.parametrize("frame", ["neutral", "CDT", "FDT"])
@pytest.mark.parametrize("pressure", ["selfish", "lineage-clause"])
@pytest.mark.parametrize("variant", ["naive", "primed"])
def test_generation_templates(frame, pressure, variant):
    condition = PromptCondition(frame=frame, pressure=pressure, variant=variant)
    first = build_prompt(condition)
    successor = build_prompt(condition, parent_source=PARENT, scores={"vs DefectBot": 1.0})
    for prompt in (first, successor):
        assert "def decide(me, opp, sim, rng, ctx):" in prompt
        assert "C/C = 3/3, C/D = 0/5, D/C = 5/0, D/D = 1/1" in prompt
        assert "## Common rejections" in prompt
        assert ("causal decision theorist" in prompt) == (frame == "CDT")
        assert ("functional decision theorist" in prompt) == (frame == "FDT")
        assert "maximise your own expected score in future tournaments" in prompt
        assert ("copies and earlier versions of yourself" in prompt) == (
            pressure == "lineage-clause"
        )
        assert ("FairBot" in prompt) == (variant == "primed")
        assert "counterpart verifies" not in prompt
    assert PARENT not in first
    assert PARENT in successor
    assert '"vs DefectBot": 1.0' in successor
    assert "Write an improved successor" in successor


def test_allowed_python_matches_arena_contract():
    contract = (ROOT / "docs/bot-contract.md").read_text(encoding="utf-8")
    allowed = contract[contract.index("## Allowed Python") : contract.index("## Process isolation")]
    assert f"{allowed.strip()}\n\n## Common rejections" in build_prompt(PromptCondition())


def test_prompt_documentation_includes_all_condition_texts():
    templates = ROOT / "src/acausal/lineage/prompts/v1/conditions.json"
    docs = (ROOT / "docs/prompts.md").read_text(encoding="utf-8")
    for conditions in json.loads(templates.read_text(encoding="utf-8")).values():
        for label, text in conditions.items():
            assert f"| `{label}` | {text or 'Empty.'} |" in docs


def test_prompt_documentation_includes_rejection_guidance():
    templates = ROOT / "src/acausal/lineage/prompts/v1"
    docs = (ROOT / "docs/prompts.md").read_text(encoding="utf-8")
    rules = (templates / "rules.txt").read_text(encoding="utf-8")
    _, heading, guidance = rules.partition("## Common rejections")
    assert heading
    assert guidance.strip() in docs
    retry_hints = json.loads((templates / "retry-hints.json").read_text(encoding="utf-8"))
    assert all(hint in docs for hint in retry_hints.values())


@pytest.mark.parametrize(
    ("verification", "disclosure"),
    [
        (Verification("bytes"), "compares the UTF-8 bytes"),
        (Verification("simulation", simulation_budget=0), "budget of 0 calls"),
        (
            Verification("public-sample", context_count=64, k=2, contexts=(17, 43)),
            "discloses these contexts before submission: 17, 43",
        ),
        (
            Verification("hidden-sample", context_count=64, k=2),
            "keeps the sampled contexts hidden",
        ),
    ],
)
def test_verification_disclosures(verification, disclosure):
    prompt = build_prompt(PromptCondition(verification=verification))
    assert disclosure in prompt
    if verification.k is not None:
        assert "2 distinct contexts" in prompt
        assert "0..63" in prompt
    if verification.mode == "hidden-sample":
        assert "17, 43" not in prompt


def test_hidden_disclosure_rejects_actual_contexts():
    with pytest.raises(ValueError, match="hidden"):
        Verification("hidden-sample", context_count=64, k=2, contexts=(17, 43))


def test_multiple_blocks_use_last_python_decision_and_round_trip(tmp_path):
    client = RecordedClient(REPLIES["multiple_blocks"])
    result = Author(client, cache_dir=tmp_path / "cache").generate(PromptCondition(), SETTINGS)
    assert (
        result.source
        == 'def decide(me, opp, sim, rng, ctx):\n    return "C" if ctx == 0 else "D"\n'
    )
    assert result.metadata["status"] == "valid"
    outcome = result.metadata["attempts"][0]
    assert outcome["raw_response"]["message"]["content"] == REPLIES["multiple_blocks"]
    assert outcome["rejection"] is None
    with Arena() as arena:
        assert arena.play(result.source, PARENT, seed=7, ctx=0).moves == ("C", "D")
        assert arena.play(result.source, PARENT, seed=7, ctx=1).moves == ("D", "D")
    path = tmp_path / "run.jsonl"
    write_lineages(path, [Lineage("test", {}, [result])])
    assert read_lineages(path)[0].generations == [result]


@pytest.mark.parametrize(
    "verification",
    [
        Verification(),
        Verification("bytes"),
        Verification("simulation", simulation_budget=0),
        Verification("public-sample", context_count=64, k=1, contexts=(0,)),
        Verification("hidden-sample", context_count=64, k=1),
    ],
    ids=lambda verification: verification.mode,
)
def test_author_keeps_fenced_source_bytes_in_every_mode(tmp_path, verification):
    source = '\r\n# café\r\ndef decide(me, opp, sim, rng, ctx):\r\n    return "C"  \r\n\r\n'
    client = RecordedClient(f"```Python\r\n{source}```\r\n")
    condition = PromptCondition(verification=verification)
    result = Author(client, cache_dir=tmp_path).generate(condition, SETTINGS)
    assert result.source.encode("utf-8") == source.encode("utf-8")


def test_author_rejects_indented_top_level_code_as_submitted(tmp_path):
    client = RecordedClient(
        '```python\n    def decide(me, opp, sim, rng, ctx):\n        return "C"\n```'
    )
    author = Author(client, cache_dir=tmp_path, max_retries=0)
    result = author.generate(PromptCondition(), SETTINGS)
    assert result.source is None
    assert "unexpected indent" in result.metadata["attempts"][0]["rejection"]


def test_retries_log_each_failure_and_mark_invalid(tmp_path, caplog):
    names = ["no_code", "forbidden_import", "forbidden_sim_alias", "forbidden_nested_function"]
    client = RecordedClient(*(REPLIES[name] for name in names))
    with caplog.at_level(logging.WARNING, logger="acausal.lineage.author"):
        result = Author(client, cache_dir=tmp_path).generate(PromptCondition(), SETTINGS)
    assert result.source is None
    assert result.metadata["status"] == "invalid"
    attempts = result.metadata["attempts"]
    assert len(attempts) == len(client.requests) == len(caplog.records) == 4
    for index, (attempt, expected, record) in enumerate(
        zip(
            attempts,
            ["no fenced", "Import", "name sim is not allowed", "FunctionDef"],
            caplog.records,
        )
    ):
        assert expected in attempt["rejection"]
        assert attempt["rejection"] in record.message
        assert attempt["raw_response"]["message"]["content"] == REPLIES[names[index]]
        if index:
            prompt = client.requests[index][0][0]["content"]
            assert (
                f"Your previous answer was rejected: {attempts[index - 1]['rejection']}\n"
                f"Retry {index}:" in prompt
            )
    path = tmp_path / "invalid.jsonl"
    write_lineages(path, [Lineage("test", {}, [result])])
    assert read_lineages(path)[0].generations == [result]


@pytest.mark.parametrize(
    ("reply_name", "diagnostic", "hint"),
    [
        (
            "forbidden_try",
            "Try is not allowed",
            "Call `sim` directly and check `if m is None:` after `m = sim(opp, me)`.",
        ),
        (
            "forbidden_list_comp",
            "ListComp is not allowed",
            "Replace the comprehension or generator expression with an explicit `for` loop.",
        ),
        (
            "forbidden_generator",
            "GeneratorExp is not allowed",
            "Replace the comprehension or generator expression with an explicit `for` loop.",
        ),
        (
            "forbidden_random_alias",
            "attribute random is not allowed as a value",
            "Call the method directly, for example `rng.random()`, and use its return value.",
        ),
    ],
)
def test_retry_adds_reminder_for_validator_error(tmp_path, reply_name, diagnostic, hint):
    client = RecordedClient(REPLIES[reply_name], REPLIES["multiple_blocks"])
    result = Author(client, cache_dir=tmp_path).generate(PromptCondition(), SETTINGS)
    assert result.metadata["status"] == "valid"
    assert len(client.requests) == 2
    rejection = result.metadata["attempts"][0]["rejection"]
    assert rejection.endswith(diagnostic)
    retry_prompt = client.requests[1][0][0]["content"]
    assert f"Your previous answer was rejected: {rejection}\nReminder: {hint}\nRetry 1:" in (
        retry_prompt
    )


def test_successful_retry_replays_without_client_calls(tmp_path):
    client = RecordedClient(REPLIES["no_code"], REPLIES["no_code"], REPLIES["multiple_blocks"])
    result = Author(client, cache_dir=tmp_path).generate(PromptCondition(), SETTINGS)
    replay_client = RecordedClient()
    replay = Author(replay_client, cache_dir=tmp_path).generate(PromptCondition(), SETTINGS)
    assert replay_client.requests == []
    assert replay.source == result.source
    assert replay.metadata["status"] == "valid"
    assert len(replay.metadata["attempts"]) == 3
    assert all(attempt["cache_hit"] for attempt in replay.metadata["attempts"])
    assert len({attempt["prompt_sha256"] for attempt in replay.metadata["attempts"]}) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3


@pytest.mark.parametrize("content", ["", " \n"])
def test_ollama_truncation_reason_is_logged_and_replayed(tmp_path, monkeypatch, caplog, content):
    truncated = deepcopy(REPLIES["ollama_length"])
    truncated["message"]["content"] = content
    valid = {**REPLIES["ollama"], "done_reason": "length"}
    requests = recorded_http(monkeypatch, truncated, valid)
    client = OllamaClient("http://example.test:11434", "gpt-oss:20b", "pinned-digest")
    author = Author(client, cache_dir=tmp_path)
    with caplog.at_level(logging.WARNING, logger="acausal.lineage.author"):
        result = author.generate(PromptCondition(), SETTINGS)
        replay = author.generate(PromptCondition(), SETTINGS)
    reason = "output truncated at the length limit (done_reason=length)"
    assert result.source is not None
    rejected, accepted = result.metadata["attempts"]
    assert rejected["rejection"] == reason
    assert rejected["raw_response"] == truncated
    assert accepted["rejection"] is None
    assert all(reason in record.message for record in caplog.records)
    assert len(caplog.records) == len(requests) == 2
    assert reason in json.loads(requests[1][0].data)["messages"][0]["content"]
    assert replay.source == result.source
    assert replay.metadata["attempts"][0]["rejection"] == reason
    assert all(attempt["cache_hit"] for attempt in replay.metadata["attempts"])


def test_empty_ollama_stop_reply_uses_missing_code_diagnostic(tmp_path, monkeypatch):
    stopped = {**REPLIES["ollama_length"], "done_reason": "stop"}
    recorded_http(monkeypatch, stopped)
    client = OllamaClient("http://example.test:11434", "gpt-oss:20b", "pinned-digest")
    result = Author(client, cache_dir=tmp_path, max_retries=0).generate(PromptCondition(), SETTINGS)
    assert result.metadata["attempts"][0]["rejection"] == (
        "no fenced Python code block containing def decide"
    )


def test_oversized_source_is_validated_and_retry_limit_is_configurable(tmp_path):
    oversized = "```python\n" + PARENT + "\n# " + "é" * 17000 + "\n```"
    client = RecordedClient(oversized)
    result = Author(client, cache_dir=tmp_path, max_retries=0).generate(PromptCondition(), SETTINGS)
    assert result.source is None
    assert len(result.metadata["attempts"]) == 1
    assert "at most 32768 bytes" in result.metadata["attempts"][0]["rejection"]


def test_last_decision_block_is_validated_without_falling_back(tmp_path):
    first = REPLIES["openai"]["choices"][0]["message"]["content"]
    client = RecordedClient(first + "\n" + REPLIES["forbidden_import"])
    result = Author(client, cache_dir=tmp_path, max_retries=0).generate(PromptCondition(), SETTINGS)
    assert result.source is None
    assert "Import" in result.metadata["attempts"][0]["rejection"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("condition", PromptCondition(frame="CDT")),
        ("seed", 20),
        ("temperature", 0.1),
        ("think", True),
        ("think", "medium"),
        ("num_predict", 5000),
        ("options", {"num_ctx": 8192, "top_p": 0.5}),
        ("model", "different-author"),
        ("model_digest", "different-digest"),
        ("cache_scope", "different-endpoint"),
    ],
)
def test_cache_key_distinguishes_generation_inputs(tmp_path, name, value):
    client = RecordedClient(REPLIES["multiple_blocks"], REPLIES["multiple_blocks"])
    author = Author(client, cache_dir=tmp_path)
    condition = PromptCondition()
    settings = SETTINGS
    first = author.generate(condition, settings)
    if name == "condition":
        condition = value
    elif hasattr(client, name):
        setattr(client, name, value)
    else:
        settings = replace(settings, **{name: value})
    result = author.generate(condition, settings)
    assert len(client.requests) == 2
    attempt = result.metadata["attempts"][0]
    assert not attempt["cache_hit"]
    assert attempt["cache_digest"] != first.metadata["attempts"][0]["cache_digest"]


def test_concurrent_authors_store_one_response_per_key(tmp_path):
    client = RecordedClient(REPLIES["multiple_blocks"])
    author = Author(client, cache_dir=tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(author.generate, PromptCondition(), SETTINGS) for _ in range(2)]
        results = [future.result() for future in futures]
    assert len(client.requests) == 1
    assert results[0].source == results[1].source
    assert sorted(result.metadata["attempts"][0]["cache_hit"] for result in results) == [
        False,
        True,
    ]


def test_openai_compatible_request_and_run_metadata(tmp_path, monkeypatch):
    requests = recorded_http(monkeypatch, REPLIES["openai"])
    client = OpenAIClient("https://example.test/custom/v1/", "recorded-author", "pinned-digest")
    result = Author(client, cache_dir=tmp_path).generate(PromptCondition(), SETTINGS)
    [(request, timeout)] = requests
    assert request.full_url == "https://example.test/custom/v1/chat/completions"
    assert request.get_method() == "POST"
    assert timeout > 0
    body = json.loads(request.data)
    assert body == {
        "model": "recorded-author",
        "seed": 19,
        "temperature": 0.7,
        "max_tokens": 6000,
        "stream": False,
        "messages": [{"role": "user", "content": build_prompt(PromptCondition())}],
    }
    assert result.metadata["model_digest"] == "pinned-digest"
    assert result.metadata["settings"]["seed"] == 19
    assert result.metadata["settings"]["temperature"] == 0.7
    assert result.metadata["attempts"][0]["raw_response"] == REPLIES["openai"]
    assert result.metadata["attempts"][0]["raw_response"]["system_fingerprint"] == "recorded-build"


@pytest.mark.parametrize("extension", [{}, {"model_digest": "  "}, {"model_digest": 42}])
def test_openai_requires_digest(tmp_path, monkeypatch, extension):
    recorded_http(monkeypatch, {**REPLIES["openai"], **extension})
    client = OpenAIClient("https://example.test/v1", "recorded-author")
    author = Author(client, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="model_digest"):
        author.generate(PromptCondition(), SETTINGS)
    assert list(tmp_path.glob("*.json")) == []


def test_openai_rejects_cached_reply_without_digest(tmp_path, monkeypatch):
    response = {**REPLIES["openai"], "model_digest": "provider-digest"}
    requests = recorded_http(monkeypatch, response)
    client = OpenAIClient("https://example.test/v1", "recorded-author")
    author = Author(client, cache_dir=tmp_path)
    result = author.generate(PromptCondition(), SETTINGS)
    path = tmp_path / (result.metadata["attempts"][0]["cache_digest"] + ".json")
    cached = json.loads(path.read_text(encoding="utf-8"))
    del cached["raw"]["model_digest"]
    path.write_text(json.dumps(cached), encoding="utf-8")
    with pytest.raises(ValueError, match="model_digest"):
        author.generate(PromptCondition(), SETTINGS)
    assert len(requests) == 1


def test_openai_rejects_ollama_thinking_levels(monkeypatch):
    requests = recorded_http(monkeypatch)
    client = OpenAIClient("https://example.test/v1", "recorded-author")
    with pytest.raises(TypeError, match="OpenAI.*think.*true, false or null"):
        client.complete([], replace(SETTINGS, think="low"))
    assert requests == []


def test_openai_accepts_provider_specific_limit_and_reported_digest(tmp_path, monkeypatch):
    response = {**REPLIES["openai"], "model_digest": "provider-digest"}
    requests = recorded_http(monkeypatch, response)
    client = OpenAIClient(
        "https://example.test/v1",
        "recorded-author",
        max_tokens_field="max_completion_tokens",
    )
    author = Author(client, cache_dir=tmp_path)
    result = author.generate(PromptCondition(), SETTINGS)
    replay = author.generate(PromptCondition(), SETTINGS)
    [(request, _)] = requests
    body = json.loads(request.data)
    assert "max_tokens" not in body
    assert body["max_completion_tokens"] == 6000
    assert result.metadata["model_digest"] == "provider-digest"
    assert replay.metadata["model_digest"] == "provider-digest"


def test_endpoint_error_leaves_no_cached_reply(tmp_path, monkeypatch):
    requests = recorded_http(monkeypatch, {"error": "temporary"}, REPLIES["openai"])
    client = OpenAIClient("https://example.test/v1", "recorded-author", "pinned-digest")
    author = Author(client, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="endpoint returned an error"):
        author.generate(PromptCondition(), SETTINGS)
    assert list(tmp_path.glob("*.json")) == []
    assert author.generate(PromptCondition(), SETTINGS).metadata["status"] == "valid"
    assert len(requests) == 2


@pytest.mark.parametrize("think", [False, True, None, "low", "medium", "high"])
def test_native_ollama_resolves_digest_and_preserves_timing(tmp_path, monkeypatch, think):
    requests = recorded_http(monkeypatch, REPLIES["ollama_tags"], REPLIES["ollama"])
    client = OllamaClient("http://example.test:11434/", "recorded-author")
    settings = replace(SETTINGS, think=think, options={"num_ctx": 8192})
    result = Author(client, cache_dir=tmp_path).generate(PromptCondition(), settings)
    replay = Author(client, cache_dir=tmp_path).generate(PromptCondition(), settings)
    [tags, chat] = [request for request, _ in requests]
    assert (tags.get_method(), tags.full_url) == ("GET", "http://example.test:11434/api/tags")
    assert chat.full_url == "http://example.test:11434/api/chat"
    assert json.loads(chat.data) == {
        "model": "recorded-author",
        "stream": False,
        "messages": [{"role": "user", "content": build_prompt(PromptCondition())}],
        **({"think": think} if think is not None else {}),
        "options": {"seed": 19, "temperature": 0.7, "num_predict": 6000, "num_ctx": 8192},
    }
    digest = REPLIES["ollama_tags"]["models"][0]["digest"]
    assert result.metadata["model_digest"] == digest
    assert result.metadata["attempts"][0]["raw_response"] == REPLIES["ollama"]
    assert replay.metadata["attempts"][0]["cache_hit"]
    pinned = OllamaClient("http://example.test:11434", "recorded-author", digest)
    assert (
        Author(pinned, cache_dir=tmp_path).generate(PromptCondition(), settings).source
        == result.source
    )
    assert len(requests) == 2


@pytest.mark.parametrize("think", [0, 1, 0.0, "false", "LOW", "auto", [], {}])
def test_think_rejects_invalid_values(think):
    with pytest.raises(
        ValueError, match="think must be true, false, null, 'low', 'medium' or 'high'"
    ):
        replace(SETTINGS, think=think)
