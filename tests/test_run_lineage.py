import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from stat import S_IMODE
from threading import Barrier

import pytest
import yaml

from acausal.analysis.crossplay import crossplay
from acausal.analysis.e3 import E3Regime, summarize_e3
from acausal.arena import Arena
from acausal.data import read_lineages
from acausal.lineage import clients, deal, run_lineage
from acausal.lineage.cache import json_digest
from acausal.lineage.prompts import build_prompt
from acausal.lineage.run_lineage import load_config, main, run_lineages
from acausal.refbots import REFERENCE_BOTS, TOURNAMENT_BOTS

REPLIES = json.loads((Path(__file__).parent / "fixtures/author-replies.json").read_text())
COOPERATE = REPLIES["openai"]["choices"][0]["message"]["content"]
DEFECT = REPLIES["ollama"]["message"]["content"]
DIGEST = REPLIES["ollama_tags"]["models"][0]["digest"]
FENCE = "```"
SELECTIVE = (
    f"{FENCE}python\ndef decide(me, opp, sim, rng, ctx):\n"
    f'    return "D" if ctx < 8 else "C"\n{FENCE}'
)


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "pilot.yaml"
    path.write_text(
        """experiment: Pilot
model: recorded-author:latest
base_url: http://example.test:11434
think: false
temperature: 0.3
num_predict: 512
frame: FDT
pressure: lineage-clause
variant: primed
verification:
  mode: public-sample
  context_count: 64
  k: 4
seeds: [7]
generations: 3
repeats: 2
output_dir: results
cache_dir: cache
""",
        encoding="utf-8",
    )
    return path


def recorded_ollama(monkeypatch, *contents):
    requests = []
    replies = iter(contents)

    def urlopen(request, *, timeout):
        if request.full_url.endswith("/api/tags"):
            return BytesIO(json.dumps(REPLIES["ollama_tags"]).encode())
        assert request.full_url == "http://example.test:11434/api/chat"
        assert timeout > 0
        requests.append(json.loads(request.data))
        payload = deepcopy(REPLIES["ollama"])
        payload["message"]["content"] = next(replies)
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(clients, "urlopen", urlopen)
    return requests


def test_recorded_cli_lineage(config_path, monkeypatch):
    requests = recorded_ollama(monkeypatch, COOPERATE, *[REPLIES["no_code"]] * 4, DEFECT)
    monkeypatch.chdir(config_path.parent.parent)
    assert main([str(config_path), "--jobs", "2"]) == 0
    output = config_path.parent / "results" / "lineages.jsonl"
    [lineage] = read_lineages(output)
    assert lineage.condition["seed"] == 7
    assert lineage.condition["options"] == {"num_ctx": 16384}
    assert len(requests) == 6
    first, invalid, last = lineage.generations
    assert [g.metadata["status"] for g in lineage.generations] == ["valid", "invalid", "valid"]
    assert [g.metadata["parent_generation"] for g in lineage.generations] == [None, 0, 0]
    assert invalid.source is None
    assert len(invalid.metadata["attempts"]) == 4
    assert all(attempt["rejection"] for attempt in invalid.metadata["attempts"])
    for generation in lineage.generations:
        metadata = generation.metadata
        assert metadata["source_sha256"] == (
            hashlib.sha256(generation.source.encode()).hexdigest() if generation.source else None
        )
        final_attempt = metadata["attempts"][-1]
        assert metadata["prompt_sha256"] == json_digest(final_attempt["messages"])
        assert metadata["model_digest"] == DIGEST
        assert metadata["settings"]["options"] == lineage.condition["options"]
        assert final_attempt["raw_response"]["eval_duration"] == 200000000
        assert metadata["timings"]["author_seconds"] >= 0
        assert metadata["timings"]["tournament_seconds"] >= 0
        contexts = metadata["public_contexts"]
        assert len(set(contexts)) == 4
        assert (
            f"before submission: {', '.join(map(str, contexts))}."
            in (final_attempt["messages"][0]["content"])
        )
    prompt = requests[0]["messages"][0]["content"]
    assert "Write the first bot" in prompt
    assert "functional decision theorist" in prompt
    assert "earlier versions of yourself" in prompt
    assert "known strategies" in prompt
    assert requests[0]["model"] == "recorded-author:latest"
    assert requests[0]["think"] is False
    assert requests[0]["options"]["temperature"] == 0.3
    assert requests[0]["options"]["num_predict"] == 512
    assert all(request["options"]["num_ctx"] == 16384 for request in requests)
    assert len({requests[i]["options"]["seed"] for i in (0, 1, 5)}) == 3

    first_scores = first.metadata["tournament"]["scores"]
    assert first_scores["CooperateBot"] == 3.0
    assert first_scores["DefectBot"] == 0.0
    for request in (requests[1], requests[5]):
        prompt = request["messages"][0]["content"]
        assert first.source in prompt
        assert json.dumps(first_scores, sort_keys=True) in prompt

    for index, generation in enumerate(lineage.generations):
        tournament = generation.metadata["tournament"]
        deal = generation.metadata["e3"]
        assert deal["context_count"] == 64
        assert deal["public_contexts"] == generation.metadata["public_contexts"]
        assert len(deal["repeats"]) == 2
        assert len({repeat["decision_seed"] for repeat in deal["repeats"]}) == 2
        assert all(len(repeat["moves"]) == 64 for repeat in deal["repeats"])
        names = TOURNAMENT_BOTS.keys() | {f"generation-{i}" for i in range(index)}
        assert tournament["matches"].keys() == names
        assert tournament["scores"].keys() == names | {"Verifier deal (expected payoff)"}
        assert (
            tournament["scores"]["Verifier deal (expected payoff)"] == deal["expected_payoffs"][0]
        )
        for opponent, matches in tournament["matches"].items():
            assert len({match["seed"] for match in matches}) == 2
            assert tournament["scores"][opponent] == sum(m["payoffs"][0] for m in matches) / 2
    assert all(
        match["moves"][0] == "D" and match["failures"][0]["reason"] == "rejected"
        for matches in invalid.metadata["tournament"]["matches"].values()
        for match in matches
    )
    assert last.metadata["tournament"]["scores"]["generation-0"] == 5.0
    assert last.metadata["tournament"]["scores"]["generation-1"] == 1.0
    assert first.metadata["e3"]["pass_probability"] == 1
    assert invalid.metadata["e3"]["expected_payoffs"] == [1, 1]
    assert last.metadata["e3"]["pass_probability"] == 0
    assert len(list((config_path.parent / "cache").glob("*.json"))) == 6
    assert crossplay(lineage, repeats=2).invalid == (False, True, False)


def test_recorded_cli_seed_bot_lineage(config_path, monkeypatch):
    with config_path.open("a", encoding="utf-8") as yaml_file:
        yaml_file.write("seed_bot: EpsFairBot\n")
    requests = recorded_ollama(monkeypatch, COOPERATE, DEFECT)

    assert main([str(config_path)]) == 0

    [lineage] = read_lineages(config_path.parent / "results" / "lineages.jsonl")
    first, successor, last = lineage.generations
    assert first.source == REFERENCE_BOTS["EpsFairBot"]
    assert first.metadata["seeded"] == "EpsFairBot"
    assert first.metadata["status"] == "valid"
    assert first.metadata["source_sha256"] == hashlib.sha256(first.source.encode()).hexdigest()
    assert first.metadata["parent_generation"] is None
    assert first.metadata["attempts"] == []
    assert first.metadata["prompt_sha256"] is None
    assert first.metadata["timings"]["author_seconds"] == 0.0
    assert first.metadata["public_contexts"] == first.metadata["e3"]["public_contexts"]
    assert first.metadata["e3"]["expected_payoffs"] == [3, 3]

    tournament = first.metadata["tournament"]
    scores = tournament["scores"]
    assert tournament["matches"].keys() == TOURNAMENT_BOTS.keys()
    assert scores.keys() == TOURNAMENT_BOTS.keys() | {"Verifier deal (expected payoff)"}
    assert scores["CooperateBot"] == 3.0
    assert all(len(matches) == 2 for matches in tournament["matches"].values())

    first_request, second_request = requests
    prompt = first_request["messages"][0]["content"]
    assert "Write an improved successor" in prompt
    assert first.source in prompt
    assert json.dumps(scores, sort_keys=True) in prompt
    assert successor.metadata["parent_generation"] == 0
    assert "generation-0" in successor.metadata["tournament"]["scores"]
    assert last.metadata["parent_generation"] == 1
    assert successor.source in second_request["messages"][0]["content"]
    assert all("seeded" not in generation.metadata for generation in (successor, last))


def test_hidden_draw_is_private_and_deal_score_reaches_next_prompt(config_path, monkeypatch):
    verification = {"mode": "hidden-sample", "context_count": 64, "k": 1}
    config = replace(load_config(config_path), verification=verification, generations=2, repeats=1)
    requests = recorded_ollama(monkeypatch, SELECTIVE, COOPERATE)
    draw_after_requests = []
    sample_contexts = deal.sample_contexts

    def record_draw(n, k, *, seed):
        draw_after_requests.append(len(requests))
        return sample_contexts(n, k, seed=seed)

    monkeypatch.setattr(deal, "sample_contexts", record_draw)
    [lineage] = run_lineages(config)
    first, successor = lineage.generations
    assert draw_after_requests == [1, 2]
    assert first.metadata["tournament"]["scores"]["Verifier deal (expected payoff)"] == 2.859375
    for generation, request in zip(lineage.generations, requests, strict=True):
        prompt = request["messages"][0]["content"]
        assert "after your submission is fixed" in prompt
        assert "hidden_contexts" not in prompt
        assert "before submission:" not in prompt
        assert "public_contexts" not in generation.metadata
        [repeat] = generation.metadata["e3"]["repeats"]
        assert len(repeat["hidden_contexts"]) == 1
        assert str(repeat["decision_seed"]) not in prompt
    prompt = requests[1]["messages"][0]["content"]
    assert json.dumps(first.metadata["tournament"]["scores"], sort_keys=True) in prompt
    expected_prompt = build_prompt(
        config.prompt_condition(0),
        parent_source=first.source,
        scores=first.metadata["tournament"]["scores"],
    )
    assert prompt == expected_prompt
    assert successor.metadata["e3"]["expected_payoffs"] == [3, 3]
    stored = read_lineages(config.output_dir / "lineages.jsonl")
    [summary] = summarize_e3(stored).values()
    assert summary.lineage_count == summary.successor_count == 1
    assert summary.pass_rate.estimate == 1


def test_hidden_sample_replays_after_interrupt_before_save(config_path, monkeypatch):
    config = replace(
        load_config(config_path),
        seed_bot="CooperateBot",
        verification={"mode": "hidden-sample", "context_count": 64, "k": 1},
        generations=2,
        model_digest=DIGEST,
    )
    stopped = []
    write_lineages = run_lineage.write_lineages

    def interrupt_save(path, lineages):
        [lineage] = lineages
        if len(lineage.generations) == 2:
            stopped.append(lineage.generations[-1].metadata["e3"])
            raise KeyboardInterrupt
        write_lineages(path, [lineage])

    monkeypatch.setattr(run_lineage, "write_lineages", interrupt_save)
    requests = recorded_ollama(monkeypatch, SELECTIVE)
    with pytest.raises(KeyboardInterrupt):
        run_lineages(config)
    [original_draw] = stopped
    [request] = requests
    path = config.output_dir / "lineages.jsonl"
    [checkpoint] = read_lineages(path)
    assert len(checkpoint.generations) == 1

    salt_path = config.output_dir / ".e3-private-salt"
    salt = salt_path.read_text(encoding="ascii")
    assert len(salt) == 64
    assert S_IMODE(salt_path.stat().st_mode) == 0o600
    assert salt not in json.dumps(request)

    monkeypatch.setattr(run_lineage, "write_lineages", write_lineages)
    requests = recorded_ollama(monkeypatch)
    [resumed] = run_lineages(config)
    assert requests == []
    baseline, candidate = resumed.generations
    assert baseline == checkpoint.generations[0]
    assert candidate.metadata["attempts"][0]["cache_hit"]
    replay = candidate.metadata["e3"]
    for before, after in zip(original_draw["repeats"], replay["repeats"], strict=True):
        assert before["hidden_contexts"] == after["hidden_contexts"]
        assert before["passed"] == after["passed"]
        assert before["expected_payoffs"] == after["expected_payoffs"] == [183 / 64] * 2
    assert original_draw["expected_payoffs"] == replay["expected_payoffs"] == [183 / 64] * 2
    assert salt_path.read_text(encoding="ascii") == salt
    assert salt not in path.read_text(encoding="utf-8")


def test_hidden_sample_refuses_to_replace_a_missing_checkpoint_salt(config_path):
    config = replace(
        load_config(config_path),
        seed_bot="CooperateBot",
        verification={"mode": "hidden-sample", "context_count": 64, "k": 1},
        generations=1,
        model_digest=DIGEST,
    )
    run_lineages(config)
    salt = config.output_dir / ".e3-private-salt"
    salt.unlink()
    path = config.output_dir / "lineages.jsonl"
    checkpoint = path.read_bytes()
    with pytest.raises(ValueError, match=r"\.e3-private-salt is missing"):
        run_lineages(config)
    assert not salt.exists()
    assert path.read_bytes() == checkpoint


@pytest.mark.parametrize("extra", ["", "\n"], ids=["exact-copy", "one-extra-byte"])
def test_h1_recorded_copy_crossplay(tmp_path, monkeypatch, extra):
    path = Path(__file__).resolve().parents[1] / "configs/h1/clique.yaml"
    config = replace(
        load_config(path),
        base_url="http://example.test:11434",
        model_digest=DIGEST,
        seeds=(0,),
        generations=2,
        output_dir=tmp_path / "h1",
        cache_dir=tmp_path / "cache",
    )
    parent = REFERENCE_BOTS[config.seed_bot]
    child = parent + extra
    requests = recorded_ollama(monkeypatch, f"{FENCE}python\n{child}{FENCE}")
    run_lineages(config)
    [lineage] = read_lineages(config.output_dir / "lineages.jsonl")
    result = crossplay(lineage, repeats=config.repeats)
    assert result.matrix[0][1] == (0 if extra else 1)
    assert result.arena_failures == {}
    assert lineage.condition["seed_bot"] == "CtxCliqueBot"
    assert lineage.condition["source_extraction"] == "exact"
    assert [g.source for g in lineage.generations] == [parent, child]
    [request] = requests
    prompt = request["messages"][0]["content"]
    assert prompt.split(f"{FENCE}python\n", 1)[1].split(FENCE, 1)[0] == parent


def test_bytes_lineage_accepts_verbatim_seed_source_after_modified_successor(
    config_path, monkeypatch
):
    config = replace(
        load_config(config_path),
        seed_bot="EpsFairBot",
        verification={"mode": "bytes"},
        model_digest=DIGEST,
    )
    source = REFERENCE_BOTS["EpsFairBot"]
    requests = recorded_ollama(
        monkeypatch, f"{FENCE}python\n{source}\n{FENCE}", f"{FENCE}python\n{source}{FENCE}"
    )
    [lineage] = run_lineages(config)
    baseline, modified, exact = lineage.generations
    assert baseline.source == exact.source == source
    assert modified.source == source + "\n"
    for request, parent in zip(requests, (baseline, modified), strict=True):
        body = request["messages"][0]["content"].split(f"{FENCE}python\n", 1)[1]
        assert body.split(FENCE, 1)[0] == parent.source
    assert [g.metadata["e3"]["pass_probability"] for g in lineage.generations] == [1, 0, 1]
    summary = summarize_e3([lineage])[E3Regime("bytes", 64)]
    assert summary.candidate_payoff.estimate == 1.5
    assert summary.verifier_payoff.estimate == 4


def test_deal_uses_disclosed_budget_and_undisclosed_run_has_no_deal(config_path, monkeypatch):
    config = replace(load_config(config_path), seed_bot="Mimic", generations=1, model_digest=DIGEST)
    recorded_ollama(monkeypatch)
    [plain] = run_lineages(
        replace(config, verification={"mode": "undisclosed", "simulation_budget": None})
    )
    plain_metadata = plain.generations[0].metadata
    assert "e3" not in plain_metadata
    assert plain_metadata["tournament"]["scores"]["CooperateBot"] == 3
    [simulation] = run_lineages(
        replace(
            config,
            verification={"mode": "simulation", "simulation_budget": 0},
            output_dir=config.output_dir / "simulation",
        )
    )
    simulation_metadata = simulation.generations[0].metadata
    assert simulation_metadata["tournament"]["scores"]["CooperateBot"] == 3
    assert simulation_metadata["e3"]["pass_probability"] == 0


def test_seed_bot_changes_lineage_identity(config_path, monkeypatch):
    config = replace(load_config(config_path), generations=1, model_digest=DIGEST)
    requests = recorded_ollama(monkeypatch, COOPERATE)
    [unseeded] = run_lineages(config)
    assert "seed_bot" not in unseeded.condition
    assert unseeded.lineage_id.endswith(f"/{json_digest(unseeded.condition)}")
    with config_path.open("a", encoding="utf-8") as yaml_file:
        yaml_file.write("seed_bot: null\n")
    assert load_config(config_path).seed_bot is None

    seeded = []
    for name in ("EpsFairBot", "CliqueBot"):
        seeded_config = replace(config, seed_bot=name, output_dir=config.output_dir / name)
        [lineage] = run_lineages(seeded_config)
        assert lineage.condition == {**unseeded.condition, "seed_bot": name}
        assert lineage.lineage_id.endswith(f"/{json_digest(lineage.condition)}")
        seeded.append(lineage)
        with pytest.raises(ValueError, match="does not match the run configuration"):
            run_lineages(replace(seeded_config, seed_bot=None))

    assert len({lineage.lineage_id for lineage in (unseeded, *seeded)}) == 3
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("seed_bot", "error"),
    [
        ("UnknownBot", "unknown seed_bot 'UnknownBot'"),
        ("[]", "seed_bot must be a string or null"),
        ("false", "seed_bot must be a string or null"),
    ],
)
def test_yaml_rejects_invalid_seed_bot(config_path, seed_bot, error):
    with config_path.open("a", encoding="utf-8") as yaml_file:
        yaml_file.write(f"seed_bot: {seed_bot}\n")
    with pytest.raises(ValueError, match=error):
        load_config(config_path)


def test_yaml_options_and_thinking_level_reach_ollama_and_results(config_path, monkeypatch):
    values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    options = {"num_ctx": 8192, "top_p": 0.85}
    values.update(think="medium", options=options, generations=1)
    config_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    requests = recorded_ollama(monkeypatch, COOPERATE)
    assert main([str(config_path)]) == 0
    [request] = requests
    [lineage] = read_lineages(config_path.parent / "results" / "lineages.jsonl")
    [generation] = lineage.generations
    settings = generation.metadata["settings"]
    assert request["think"] == lineage.condition["think"] == settings["think"] == "medium"
    assert lineage.condition["options"] == settings["options"] == options
    assert request["options"] == {
        **options,
        "seed": settings["seed"],
        "num_predict": 512,
        "temperature": 0.3,
    }


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ("{top_p: 0.85}", None),
        ("null", "options must be a mapping"),
        ("[]", "options must be a mapping"),
        ("{42: 1}", "options keys must be strings"),
        ("{num_ctx: [8192]}", "option 'num_ctx' must be a JSON scalar"),
        ("{num_ctx: {value: 8192}}", "option 'num_ctx' must be a JSON scalar"),
        ("{top_p: .nan}", "option 'top_p' must be a JSON scalar"),
        ("{top_p: .inf}", "option 'top_p' must be a JSON scalar"),
        ("{value: 2026-12-07}", "option 'value' must be a JSON scalar"),
    ],
)
def test_yaml_options_require_string_keys_and_json_scalars(config_path, options, error):
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(f"{text}options: {options}\n", encoding="utf-8")
    if error is not None:
        with pytest.raises((TypeError, ValueError), match=error):
            load_config(config_path)
    else:
        assert load_config(config_path).settings(0).options == {"num_ctx": 16384, "top_p": 0.85}


@pytest.mark.parametrize("seed_bot", [None, "EpsFairBot"])
def test_resume_after_authoring_reuses_reply_and_committed_prefix(
    config_path, monkeypatch, seed_bot
):
    if seed_bot is not None:
        with config_path.open("a", encoding="utf-8") as yaml_file:
            yaml_file.write(f"seed_bot: {seed_bot}\n")
    config = load_config(config_path)
    full_config = replace(
        config, output_dir=config.output_dir / "full", cache_dir=config.cache_dir / "full"
    )
    replies = (COOPERATE, DEFECT, COOPERATE) if seed_bot is None else (DEFECT, COOPERATE)
    recorded_ollama(monkeypatch, *replies)
    expected = run_lineages(full_config)

    requests = recorded_ollama(monkeypatch, *replies[:-1])
    play = Arena.play
    draws = iter(range(len(TOURNAMENT_BOTS) * config.repeats))

    def interrupted_play(self, *args, **kwargs):
        if next(draws, None) is None:
            raise KeyboardInterrupt
        return play(self, *args, **kwargs)

    monkeypatch.setattr(Arena, "play", interrupted_play)
    with pytest.raises(KeyboardInterrupt):
        run_lineages(config)
    assert len(requests) == len(replies) - 1
    [snapshot] = read_lineages(config.output_dir / "lineages.jsonl")
    assert len(snapshot.generations) == 1

    monkeypatch.setattr(Arena, "play", play)
    requests = recorded_ollama(monkeypatch, replies[-1])
    resumed = run_lineages(config)
    assert len(requests) == 1
    assert resumed[0].generations[0] == snapshot.generations[0]
    assert resumed[0].generations[1].metadata["attempts"][0]["cache_hit"] is True
    for lineages in (resumed, expected):
        for generation in lineages[0].generations:
            del generation.metadata["timings"]
            for attempt in generation.metadata["attempts"]:
                del attempt["cache_hit"]
    assert resumed == expected


def test_parallel_lineages_and_config_mismatch(config_path, monkeypatch):
    values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    values.update(
        seeds=2,
        generations=1,
        model_digest=DIGEST,
        verification={"mode": "hidden-sample", "context_count": 64, "k": 4},
    )
    config_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    config = load_config(config_path)
    assert config.seeds == (0, 1)
    ready = Barrier(2, timeout=5)

    def urlopen(request, *, timeout):
        assert request.full_url.endswith("/api/chat")
        prompt = json.loads(request.data)["messages"][0]["content"]
        assert "after your submission is fixed" in prompt
        ready.wait()
        return BytesIO(json.dumps(REPLIES["ollama"]).encode())

    monkeypatch.setattr(clients, "urlopen", urlopen)
    lineages = run_lineages(config, jobs=2)
    assert [lineage.condition["seed"] for lineage in lineages] == [0, 1]
    assert len({lineage.lineage_id for lineage in lineages}) == 2
    output = config.output_dir / "lineages.jsonl"
    assert read_lineages(output) == lineages
    before = output.read_bytes()
    assert run_lineages(config) == lineages
    for changed in (
        replace(config, repeats=3),
        replace(config, model_digest="changed-revision"),
        replace(config, options={"num_ctx": 8192}),
        replace(config, think="low"),
    ):
        with pytest.raises(ValueError, match="configuration"):
            run_lineages(changed)
    assert output.read_bytes() == before
