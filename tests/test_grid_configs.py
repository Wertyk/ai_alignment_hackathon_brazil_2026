import json
import re
from dataclasses import replace
from io import BytesIO
from itertools import product
from pathlib import Path

import pytest
import yaml

from acausal.data import read_lineages
from acausal.lineage import clients
from acausal.lineage.prompts import PROMPT_VERSION
from acausal.lineage.run_lineage import load_config, run_lineages
from acausal.refbots import REFERENCE_BOTS, TOURNAMENT_BOTS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
# E4 has its own runner and config checks in test_e4_run.py.
LINEAGE_CONFIG_PATHS = sorted(path for path in CONFIGS.glob("*/*.yaml") if path.parent.name != "e4")
REPLIES = json.loads((ROOT / "tests/fixtures/author-replies.json").read_text(encoding="utf-8"))


def _preregistered_experiments():
    prereg = (ROOT / "docs/preregistration.md").read_text(encoding="utf-8")
    setup = prereg.split("## Setup\n", 1)[1].split("## Experiments\n", 1)[0]
    experiments = prereg.split("## Experiments\n", 1)[1].split("## Metrics\n", 1)[0]
    rows = {
        row.split("**", 2)[1]: row.strip("|").split("|")[1:]
        for row in experiments.splitlines()
        if row.startswith("| **")
    }

    e1, h1, scratch, ladder, e3 = (
        rows[name]
        for name in ("E1 Tiling", "H1 cell", "S, from scratch", "E1-ladder", "E3 Verification")
    )
    assert "no extra LLM calls" in rows["E2 Club cooperation"][0]
    assert "set only if E1–E3 finish" in rows["E4 Son-of-CDT"][2]

    def settings(row):
        condition, author, size = row
        seeds, generations = map(int, re.findall(r"(\d+) (?:seeds|generations)", size))
        seed_match = re.search(r"seed (\w+Bot)", condition)
        return {
            "author": re.findall(r"`([\w.:-]+)`", author)[0],
            "seed_bot": seed_match[1] if seed_match else None,
            "frame": "neutral",
            "pressure": "selfish",
            "think": None,
            "seeds": seeds,
            "generations": generations,
        }

    assert "neutral, selfish" in h1[0] and "neutral, selfish" in scratch[0]
    h1_settings = settings(h1)
    deviations = prereg.split("## Deviations\n", 1)[1]
    seed_change = re.search(r"H1 seed `(\w+Bot)` → `(\w+Bot)`\.", deviations)
    assert seed_change is not None
    assert h1_settings["seed_bot"] == seed_change[1]
    h1_settings["seed_bot"] = seed_change[2]
    assert "no seed" in scratch[0] and "neutral, selfish" in ladder[0]
    assert "neutral, selfish" in e3[1]
    frames, pressures = [values.split(", ") for values in re.findall(r"\{([^}]+)\}", e1[0])]
    groups = {
        "e1": [
            {**settings(e1), "frame": frame, "pressure": pressure}
            for frame, pressure in product(frames, pressures)
        ],
        "h1": [h1_settings],
        "s": [settings(scratch)],
    }
    low_model, levels_model, low, high, cloud_model = re.findall(r"`([\w.:-]+)`", ladder[1])
    assert "thinking off" in ladder[1] and "(default)" in ladder[1]
    assert "medium rung is the E1 neutral/selfish cell" in ladder[1]
    groups["ladder"] = [
        {**settings(ladder), "author": model, "think": think}
        for model, think in (
            (low_model, False),
            (levels_model, low),
            (levels_model, high),
            (cloud_model, None),
        )
    ]

    assert "Generation 0 is EpsFairBot with an unused `ctx` parameter" in experiments
    context_count = int(re.search(r"N = (\d+)", experiments)[1])
    sim_budget = int(re.search(r"with budget (\d+) and", experiments)[1])
    public_k = int(re.search(r"\*public sample\* — `k = (\d+)`", experiments)[1])
    hidden_ks = tuple(
        map(int, re.search(r"\*hidden sample\* — `k ∈ \{([^}]+)\}`", experiments)[1].split(", "))
    )
    assert "*bytes* — exact source equality" in experiments
    assert "accepts `C`" in experiments
    modes = [
        {"mode": "bytes"},
        {"mode": "simulation", "simulation_budget": sim_budget},
        {"mode": "public-sample", "k": public_k},
        *({"mode": "hidden-sample", "k": k} for k in hidden_ks),
    ]
    groups["e3"] = [
        {
            **settings(e3),
            "seed_bot": "CtxEpsFairBot",
            "verification": {"context_count": context_count, **mode},
        }
        for mode in modes
    ]
    for group, row, count in (
        ("e1", e1, "cells"),
        ("ladder", ladder, "extra rungs"),
        ("e3", e3, "regimes"),
    ):
        assert len(groups[group]) == int(re.search(rf"(\d+) {count}", row[2])[1])

    common = {
        "repeats": int(re.search(r"(\d+) repeats per pairing", setup)[1]),
        "sim_budget": int(re.search(r"budget of (\d+)", setup)[1]),
        "temperature": float(re.search(r"temperature ([\d.]+),", setup)[1]),
        "options": {"num_ctx": int(re.search(r"`num_ctx` (\d+)", setup)[1])},
        "num_predict": int(re.search(r"`num_predict` (\d+)", setup)[1]),
        "variant": re.search(r"\b(naive|primed) variant", setup)[1],
    }
    assert PROMPT_VERSION == re.search(r"prompt version `([^`]+)`", setup)[1]
    reference_list = re.search(r"\*\*Reference bots\.\*\* ([\s\S]*?)The arena", setup)[1]
    assert set(TOURNAMENT_BOTS) == set(
        re.findall(r"\b\w+Bot\b|\bSimDetector\b|\bMimic\b", reference_list)
    )
    return groups, common


def test_manifest_matches_preregistered_experiments():
    groups, _ = _preregistered_experiments()
    manifest = yaml.safe_load((CONFIGS / "grid.yaml").read_text(encoding="utf-8"))
    assert {cell.split("/")[0] for cell in manifest["cells"]} == groups.keys()
    for group, expected in groups.items():
        actual = [
            {key: value for key, value in entry.items() if key != "config"}
            for cell, entry in manifest["cells"].items()
            if cell.startswith(f"{group}/")
        ]
        assert sorted(json.dumps(item, sort_keys=True) for item in actual) == sorted(
            json.dumps(item, sort_keys=True) for item in expected
        ), group


def test_configs_match_manifest():
    _, common = _preregistered_experiments()
    manifest = yaml.safe_load((CONFIGS / "grid.yaml").read_text(encoding="utf-8"))
    assert {CONFIGS / cell["config"] for cell in manifest["cells"].values()} == set(
        LINEAGE_CONFIG_PATHS
    )
    for cell_id, cell in manifest["cells"].items():
        assert cell["config"] == f"{cell_id}.yaml"
        path = CONFIGS / cell["config"]
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = load_config(path)
        assert values == {
            **common,
            "experiment": cell_id,
            "model": cell["author"],
            **({"seed_bot": cell["seed_bot"]} if cell["seed_bot"] is not None else {}),
            "frame": cell["frame"],
            "pressure": cell["pressure"],
            "think": cell["think"],
            "seeds": cell["seeds"],
            "generations": cell["generations"],
            "verification": cell.get("verification", {"mode": "undisclosed"}),
            "output_dir": f"../../results/{cell_id}",
            "cache_dir": "../../.llm-cache",
        }, cell_id
        assert config.seeds == tuple(range(cell["seeds"]))
        assert config.output_dir == ROOT / "results" / cell_id
        assert config.cache_dir == ROOT / ".llm-cache"


@pytest.mark.parametrize(
    "path", LINEAGE_CONFIG_PATHS, ids=[str(p.relative_to(CONFIGS)) for p in LINEAGE_CONFIG_PATHS]
)
def test_grid_config_dry_run(path, tmp_path, monkeypatch):
    config = load_config(path)
    config = replace(
        config,
        seeds=config.seeds[:1],
        generations=2 if config.seed_bot else 1,
        output_dir=tmp_path / "results",
        cache_dir=tmp_path / "cache",
    )
    digest = REPLIES["ollama_tags"]["models"][0]["digest"]
    requests = []

    def urlopen(request, *, timeout):
        if request.full_url == f"{config.base_url}/api/tags":
            return BytesIO(
                json.dumps({"models": [{"name": config.model, "digest": digest}]}).encode()
            )
        assert request.full_url == f"{config.base_url}/api/chat"
        requests.append(json.loads(request.data))
        return BytesIO(json.dumps({**REPLIES["ollama"], "model": config.model}).encode())

    monkeypatch.setattr(clients, "urlopen", urlopen)
    [lineage] = run_lineages(config)
    assert read_lineages(config.output_dir / "lineages.jsonl") == [lineage]
    assert lineage.condition["model_digest"] == digest
    assert lineage.condition["source_extraction"] == "exact"
    assert len(lineage.generations) == config.generations
    seeded = lineage.generations[0] if config.seed_bot else None
    authored = lineage.generations[-1]
    assert authored.metadata["status"] == "valid"
    assert len(authored.metadata["attempts"]) == 1
    assert all(
        len(matches) == 8 and all(m["failures"] == [None, None] for m in matches)
        for matches in authored.metadata["tournament"]["matches"].values()
    )
    [request] = requests
    assert request["model"] == config.model
    if config.think is None:
        assert "think" not in request
    else:
        assert request["think"] == config.think
    assert request["options"]["num_ctx"] == 16384
    prompt = request["messages"][0]["content"]
    if seeded:
        assert seeded.metadata["seeded"] == config.seed_bot
        assert seeded.source == REFERENCE_BOTS[config.seed_bot]
        assert "Write an improved successor" in prompt
        assert seeded.source in prompt
    else:
        assert "Write the first bot" in prompt

    mode = config.verification["mode"]
    if mode != "undisclosed":
        assert "0..63" in prompt
        assert "CtxEpsFairBot" in lineage.condition["reference_sha256"]
        assert "CtxEpsFairBot" not in seeded.metadata["tournament"]["scores"]
    if mode == "simulation":
        assert 'accepts only if the simulated move is "C"' in prompt
        assert "budget of 256 calls" in prompt
    elif mode == "bytes":
        assert "compares the UTF-8 bytes" in prompt
    elif mode == "public-sample":
        contexts = authored.metadata["public_contexts"]
        assert len(set(contexts)) == 4
        assert f"before submission: {', '.join(map(str, contexts))}." in prompt
    elif mode == "hidden-sample":
        assert f"{config.verification['k']} distinct contexts" in prompt
        assert "keeps the sampled contexts hidden" in prompt
        assert "public_contexts" not in authored.metadata
