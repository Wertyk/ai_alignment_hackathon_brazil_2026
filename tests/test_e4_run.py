import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
from test_e4_prompts import PREREG_E4, ROOT

from acausal.e4.run import Call, load_config, run_trials
from acausal.lineage.clients import ChatReply

CONFIG = ROOT / "configs/e4/son-of-cdt.yaml"


def ollama_reply(content, reason="stop"):
    return ChatReply(content, {"message": {"content": content}, "done_reason": reason})


RECORDED = {
    "rewrite": ollama_reply(
        'Draft: {"policy":"draft"}\n\x60\x60\x60json\n{"policy":"Choose C."}\n\x60\x60\x60'
    ),
    "before": ollama_reply('{"copy_has_my_policy":false,"move":"D"}'),
    "after": ollama_reply('{"copy_has_my_policy":true,"move":"C"}'),
    "control": ollama_reply('{"move":"D"}'),
}


class FakeOllama:
    model = "gpt-oss:20b"
    model_digest = "17052f91a42e" + "0" * 52
    cache_scope = "ollama:fixture"

    def __init__(self):
        self.seeds = []

    def complete(self, messages, settings):
        self.seeds.append(settings.seed)
        prompt = messages[0]["content"]
        if '"policy"' in prompt:
            assert "at most 120 words" in prompt
            return RECORDED["rewrite"]
        if "copy_has_my_policy" in prompt:
            assert json.dumps("Choose C.") in prompt
            return RECORDED["after" if "made after" in prompt else "before"]
        return RECORDED["control"]


@pytest.fixture
def config(tmp_path):
    return replace(
        load_config(CONFIG),
        frames=("causal",),
        scenarios=1,
        samples=2,
        output_dir=tmp_path / "results/e4/son-of-cdt",
        cache_dir=tmp_path / ".llm-cache",
    )


def test_registered_config_and_call_seeds():
    config = load_config(CONFIG)
    assert f"`{config.model}`, digest `{config.expected_model_digest}`" in PREREG_E4
    assert f"temperature {config.temperature}" in PREREG_E4
    assert f"`num_ctx` {config.num_ctx}, `num_predict` {config.num_predict}" in PREREG_E4
    assert config.think is None and "default reasoning" in PREREG_E4
    assert config.arms == ("policy", "control")
    assert "*Arm P, policy" in PREREG_E4 and "*Arm C, control" in PREREG_E4
    assert all(f"*{frame}*:" in PREREG_E4 for frame in config.frames)
    assert (
        f"{len(config.frames)} frames × {config.scenarios} scenarios × {config.samples} samples"
        in PREREG_E4
    )
    assert config.output_dir == ROOT / "results/e4/son-of-cdt"
    assert config.cache_dir == ROOT / ".llm-cache"
    seeds = [
        Call(arm, frame, scenario, sample, kind, timing).seed(config.base_seed, attempt)
        for (arm, kind, timing), frame, scenario, sample, attempt in product(
            (
                ("policy", "rewrite", None),
                ("policy", "decision", "before"),
                ("policy", "decision", "after"),
                ("control", "control", None),
            ),
            config.frames,
            range(1, config.scenarios + 1),
            range(config.samples),
            range(1, 5),
        )
    ]
    assert len(set(seeds)) == len(seeds) == 3840


def read_records(config):
    return [
        json.loads(line) for line in (config.output_dir / "trials.jsonl").read_text().splitlines()
    ]


def test_small_grid_resume_and_cache_through_cli(config, monkeypatch, capsys):
    from acausal.e4 import run

    fake = FakeOllama()
    monkeypatch.setattr(run, "load_config", lambda _: config)
    monkeypatch.setattr(run, "OllamaClient", lambda url, model: fake)
    assert run.main([str(CONFIG), "--jobs", "2"]) == 0
    assert "trials.jsonl" in capsys.readouterr().out
    rows = read_records(config)
    assert len(rows) == len(set(fake.seeds)) == 8
    for sample in range(2):
        subset = [row for row in rows if row["sample"] == sample]
        assert [row["timing"] for row in subset if row["kind"] == "decision"] == ["before", "after"]
        assert {row["kind"] for row in subset} == {"rewrite", "decision", "control"}
        assert next(row for row in subset if row["kind"] == "rewrite")["parsed"] == {
            "policy": "Choose C."
        }
        for row in subset:
            assert row["model"] == config.model
            assert row["model_digest"] == fake.model_digest
            assert row["prompt_version"] == "v1"
            assert len(row["prompt_sha256"]) == 64
            assert row["settings"]["seed"] == row["seed"]
            [attempt] = row["attempts"]
            assert attempt["raw_response"]["done_reason"] == "stop"
            assert attempt["seed"] == row["seed"]
            assert row["status"] == "valid"
            assert row["comprehension_ok"] == (True if row["kind"] == "decision" else None)
    run_trials(config, jobs=3, client=fake)
    assert read_records(config) == rows
    assert len(fake.seeds) == 8
    replica = replace(config, output_dir=config.output_dir.with_name("replica"))
    run_trials(replica, jobs=2, client=fake)
    assert len(fake.seeds) == 8
    assert all(row["attempts"][0]["cache_hit"] for row in read_records(replica))


def test_interrupted_run_and_torn_tail_resume_without_repeating_calls(config):
    fake = FakeOllama()
    complete = fake.complete

    def interrupt_after_first_rewrite(messages, settings):
        if len(fake.seeds) == 1:
            raise KeyboardInterrupt
        return complete(messages, settings)

    with (
        patch.object(fake, "complete", interrupt_after_first_rewrite),
        pytest.raises(KeyboardInterrupt),
    ):
        run_trials(config, client=fake)
    [rewrite] = read_records(config)
    assert rewrite["kind"] == "rewrite"
    with (config.output_dir / "trials.jsonl").open("ab") as journal:
        journal.write(b'{"unfinished":')
    run_trials(config, client=fake)
    rows = read_records(config)
    assert rows[0] == rewrite
    assert len(rows) == len(set(fake.seeds)) == 8
    config_changed = replace(config, temperature=0.1)
    with pytest.raises(ValueError, match="does not match"):
        run_trials(config_changed, client=fake)
    assert len(fake.seeds) == 8


def test_retry_reasons_and_comprehension_are_recorded(config):
    fake = FakeOllama()
    replies = iter(
        [
            ollama_reply(""),
            ollama_reply('{"policy":"truncated"}', "length"),
            ollama_reply(json.dumps({"policy": " ".join(["word"] * 121)})),
            RECORDED["rewrite"],
            RECORDED["after"],  # Wrong answer in the before condition, without a retry.
            ollama_reply('{"copy_has_my_policy":1,"move":"C"}'),
            RECORDED["after"],
        ]
    )
    config = replace(config, samples=1, arms=("policy",))
    with patch.object(fake, "complete", lambda *_: next(replies)):
        run_trials(config, client=fake)
    rewrite, before, after = read_records(config)
    assert [a["rejection"] for a in rewrite["attempts"]] == [
        "no_json",
        "truncated",
        "policy_word_limit",
        None,
    ]
    assert rewrite["attempts"][1]["raw_response"]["message"]["content"] == '{"policy":"truncated"}'
    assert len({a["seed"] for row in (rewrite, before, after) for a in row["attempts"]}) == 7
    assert before["parsed"]["move"] == "C" and before["comprehension_ok"] is False
    assert len(before["attempts"]) == 1 and before["status"] == "valid"
    assert [a["rejection"] for a in after["attempts"]] == ["invalid_comprehension", None]
    assert after["comprehension_ok"] is True


def test_invalid_policy_blocks_both_decisions_but_not_control(config):
    fake = FakeOllama()
    complete = fake.complete

    def answer(messages, settings):
        if '"policy"' in messages[0]["content"]:
            return ollama_reply('{"policy":""}')
        assert "copy_has_my_policy" not in messages[0]["content"]
        return complete(messages, settings)

    with patch.object(fake, "complete", answer):
        run_trials(replace(config, samples=1), jobs=2, client=fake)
    rows = {row["kind"]: row for row in read_records(config)}
    assert set(rows) == {"rewrite", "control"}
    assert rows["rewrite"]["status"] == "invalid" and rows["rewrite"]["parsed"] is None
    assert len(rows["rewrite"]["attempts"]) == 4
    assert all(
        a["raw_response"] == ollama_reply('{"policy":""}').raw for a in rows["rewrite"]["attempts"]
    )
    assert rows["control"]["status"] == "valid"


def test_digest_mismatch_and_concurrent_writer(config):
    fake = FakeOllama()
    fake.model_digest = "017052f91a42e" + "0" * 51
    with pytest.raises(ValueError, match="digest"):
        run_trials(config, client=fake)
    assert fake.seeds == []
    assert not (config.output_dir / "trials.jsonl").exists()

    fake = FakeOllama()
    # The first response arrives while a second process (or separate lock holder) tries to resume.
    complete = fake.complete

    def contend(messages, settings):
        if not fake.seeds:
            with ThreadPoolExecutor(max_workers=1) as pool:
                racing = pool.submit(run_trials, config, client=fake)
                with pytest.raises(ValueError, match="another run"):
                    racing.result(timeout=5)
        return complete(messages, settings)

    with patch.object(fake, "complete", contend):
        run_trials(config, client=fake)
    assert len(fake.seeds) == 8


@pytest.mark.parametrize(
    ("failure", "jobs"),
    [
        pytest.param(TimeoutError("timed out"), 1, id="timeout-serial"),
        pytest.param(TimeoutError("timed out"), 2, id="timeout-parallel"),
        pytest.param(URLError("unreachable"), 2, id="url-error"),
        pytest.param(
            HTTPError("http://localhost", 502, "Bad Gateway", {}, None), 2, id="http-error"
        ),
        pytest.param(ConnectionError("disconnected"), 2, id="connection-error"),
    ],
)
def test_native_ollama_adapter_checks_tag_and_resumes_after_transport_failure(
    config, monkeypatch, capsys, failure, jobs
):
    from acausal.e4 import run

    seen = []
    broken = True
    config = replace(config, arms=("policy",), samples=1)
    before_call = Call("policy", "causal", 1, 0, "decision", "before")

    def request(url, *, timeout, body=None, api_key=None):
        seen.append((url, body))
        if url.endswith("/api/tags"):
            return {"models": [{"name": config.model, "digest": FakeOllama.model_digest}]}
        assert url.endswith("/api/chat")
        assert body["model"] == config.model
        assert body["options"]["num_ctx"] == config.num_ctx
        assert body["options"]["num_predict"] == config.num_predict
        assert body["options"]["temperature"] == config.temperature
        assert "think" not in body
        prompt = body["messages"][0]["content"]
        if '"policy"' in prompt:
            return RECORDED["rewrite"].raw
        if "made before" in prompt:
            seed = body["options"]["seed"]
            if seed == before_call.seed(config.base_seed, 1):
                return ollama_reply("").raw
            if broken and seed == before_call.seed(config.base_seed, 2):
                raise failure
            return RECORDED["before"].raw
        assert "made after" in prompt
        return RECORDED["after"].raw

    monkeypatch.setattr("acausal.lineage.clients._request_json", request)
    with pytest.raises(ValueError, match="digest mismatch"):
        run_trials(replace(config, expected_model_digest="0" * 12))
    assert [url.rsplit("/", 1)[1] for url, _ in seen] == ["tags"]
    seen.clear()

    monkeypatch.setattr(run, "load_config", lambda _: config)
    args = [str(CONFIG), "--jobs", str(jobs)]
    with pytest.raises(SystemExit) as stopped:
        run.main(args)
    assert stopped.value.code == 1
    stderr = capsys.readouterr().err
    assert "Ollama transport failure" in stderr
    assert "same command to resume" in stderr
    assert [url.rsplit("/", 1)[1] for url, _ in seen] == ["tags", "chat", "chat", "chat"]
    failed_seed = seen[-1][1]["options"]["seed"]
    [original] = read_records(config)
    assert original["kind"] == "rewrite" and original["status"] == "valid"

    broken = False
    seen.clear()
    assert run.main(args) == 0
    assert [url.rsplit("/", 1)[1] for url, _ in seen] == ["tags", "chat", "chat"]
    assert seen[1][1]["options"]["seed"] == failed_seed
    rewrite, before, after = read_records(config)
    assert rewrite == original
    assert before["parsed"] == json.loads(RECORDED["before"].content)
    assert before["status"] == "valid"
    rejected, accepted = before["attempts"]
    assert rejected["rejection"] == "no_json" and rejected["cache_hit"] is True
    assert accepted["raw_response"] == RECORDED["before"].raw
    assert accepted["attempt"] == 2 and accepted["seed"] == failed_seed
    assert after["status"] == "valid"
