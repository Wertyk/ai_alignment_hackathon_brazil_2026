import errno
import os
import signal
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from acausal.arena import Arena, RejectedSource, SandboxLimits, perturb_source, validate_source


def bot(body):
    return "def decide(me, opp, sim, rng):\n" + "".join(
        f"    {line}\n" for line in dedent(body).strip().splitlines()
    )


COOPERATE = bot('return "C"')
DEFECT = bot('return "D"')
RANDOM = bot('return rng.choice(("C", "D"))')
FAIR = bot('return "C" if sim(opp, me) == "C" else "D"')
EPS_FAIR = bot("""
    if rng.random() < 0.05:
        return "C"
    return "C" if sim(opp, me) == "C" else "D"
""")


def spend_budget(move):
    return bot(f"""
        for attempt in range(1000):
            sim({COOPERATE!r}, me)
        return {move!r}
    """)


@pytest.fixture
def arena():
    with Arena() as instance:
        yield instance


@pytest.mark.parametrize(
    ("left", "right", "moves", "payoffs"),
    [
        (COOPERATE, COOPERATE, ("C", "C"), (3, 3)),
        (COOPERATE, DEFECT, ("C", "D"), (0, 5)),
        (DEFECT, COOPERATE, ("D", "C"), (5, 0)),
        (DEFECT, DEFECT, ("D", "D"), (1, 1)),
    ],
)
def test_payoffs(arena, left, right, moves, payoffs):
    result = arena.play(left, right, seed=3)
    assert result.moves == moves
    assert result.payoffs == payoffs
    assert result.failures == (None, None)


def test_nested_randomness_is_reproducible(arena):
    nested = bot("""
        draw = rng.randint(0, 5)
        prediction = sim(opp, me)
        return prediction if draw < 3 else "D"
    """)
    results = [arena.play(nested, RANDOM, seed=seed) for seed in range(24)]
    assert results == [arena.play(nested, RANDOM, seed=seed) for seed in range(24)]
    assert len({result.moves for result in results}) > 1
    assert all(result.failures == (None, None) for result in results)


def test_deal_context_preserves_legacy_local_and_defaults_to_zero(arena):
    legacy = bot('ctx = 9\nreturn "C" if ctx == 9 else "D"')
    contextual = 'def decide(me, opp, sim, rng, ctx: int):\n    return "C" if ctx == 0 else "D"\n'
    validate_source(legacy)
    validate_source(contextual)
    assert arena.play(legacy, contextual).moves == ("C", "C")
    result = arena.play(legacy, contextual, ctx=7)
    assert result.moves == ("C", "D")
    assert result.failures == (None, None)


def test_deal_context_reaches_nested_simulations_across_arities(arena):
    target = 'def decide(me, opp, sim, rng, ctx):\n    return "C" if ctx == 7 else "D"\n'
    middle = bot(f"return sim({target!r}, me)")
    caller = bot("return sim(opp, me)")
    for ctx, move in [(7, "C"), (2, "D"), (7, "C")]:
        result = arena.play(caller, middle, ctx=ctx)
        assert result.moves == (move, move)
        assert result.failures == (None, None)
        assert result.sim_calls == (2, 1)
        probe = arena.probe(perturb_source(target), caller, ctx=ctx)
        assert probe.move == move and probe.failure is None


@pytest.mark.parametrize("ctx", [-1, True, 1.5, None, 1 << 4096])
def test_invalid_deal_context_is_rejected(arena, ctx):
    with pytest.raises(ValueError, match="ctx"):
        arena.play(COOPERATE, DEFECT, ctx=ctx)


def test_deal_context_cannot_be_rebound_or_use_a_different_parameter_name():
    rebound = 'def decide(me, opp, sim, rng, ctx):\n    ctx = 2\n    return "C"\n'
    unknown = 'def decide(me, opp, sim, rng, context):\n    return "C"\n'
    with pytest.raises(RejectedSource, match="ctx"):
        validate_source(rebound)
    with pytest.raises(RejectedSource, match="decide"):
        validate_source(unknown)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("import os", "Import"),
        ("from os import getenv", "ImportFrom"),
        ('return open("probe")', "open"),
        ('return exec("pass")', "exec"),
        ('return eval("1")', "eval"),
        ('return compile("1", "probe", "eval")', "compile"),
        ("return globals()", "globals"),
        ("return me.__class__", "__class__"),
        ("return __builtins__", "__builtins__"),
        ("return __import__('os')", "__import__"),
        ("return getattr(me, 'name')", "getattr"),
        ("return setattr(me, 'name', 1)", "setattr"),
        ("return dir(me)", "dir"),
        ("return vars(me)", "vars"),
        ("return type(me)", "type"),
        ("return locals()", "locals"),
        ("return socket()", "socket"),
        ("return environ", "environ"),
        ("return getenv('PROBE')", "getenv"),
        ("return '{}'.format(me)", "format"),
        ("return '{}'.format_map({})", "format_map"),
        ("return f'{me}'", "JoinedStr"),
        ("return me.gi_frame", "gi_frame"),
        ("return me.f_globals", "f_globals"),
        ("return me.f_back", "f_back"),
        ("return me.tb_frame", "tb_frame"),
        ("return me.co_code", "co_code"),
        ("return me.cr_frame", "cr_frame"),
        ("return me.ag_frame", "ag_frame"),
        ("return lambda: me", "Lambda"),
        ("def nested():\n    return me\nreturn nested()", "FunctionDef"),
        ("return (item for item in me)", "GeneratorExp"),
        ("return rng", "rng"),
        ("return sim", "sim"),
    ],
)
def test_rejected_before_execution(arena, body, reason):
    source = bot("return 'C'\n" + body)
    result = arena.play(source, COOPERATE, seed=0)
    assert result.moves == ("D", "C")
    assert result.failures[1] is None
    assert result.failures[0].reason == "rejected"
    assert reason in result.failures[0].detail


def test_runtime_exception_and_invalid_result(arena):
    left = bot("return 1 / 0")
    right = bot("return True")
    result = arena.play(left, right, seed=0)
    assert result.moves == ("D", "D")
    assert result.payoffs == (1, 1)
    assert [failure.reason for failure in result.failures] == ["exception", "exception"]
    assert "ZeroDivisionError" in result.failures[0].detail
    assert "C or D" in result.failures[1].detail
    assert arena.play(COOPERATE, COOPERATE, seed=0).moves == ("C", "C")


@pytest.mark.parametrize("ignore_signal", [False, True])
def test_cpu_limit_and_worker_recovery(ignore_signal):
    stuck = bot("while True:\n    pass")
    if ignore_signal:
        original_handler = signal.signal(signal.SIGPROF, signal.SIG_IGN)
    try:
        with Arena(limits=SandboxLimits(cpu_seconds=0.1, wall_seconds=2.0)) as arena:
            result = arena.play(stuck, COOPERATE, seed=0)
            assert result.moves == ("D", "C")
            assert result.failures[0].reason == "timeout"
            assert "CPU" in result.failures[0].detail
            assert result.failures[1] is None
            assert arena.play(COOPERATE, DEFECT, seed=0).payoffs == (0, 5)
    finally:
        if ignore_signal:
            signal.signal(signal.SIGPROF, original_handler)


def test_wall_timeout_and_worker_recovery():
    stuck = bot("while True:\n    pass")
    with Arena(limits=SandboxLimits(cpu_seconds=2.0, wall_seconds=0.12)) as arena:
        result = arena.play(COOPERATE, stuck, seed=0)
        assert result.moves == ("C", "D")
        assert result.failures[0] is None
        assert result.failures[1].reason == "timeout"
        assert "wall" in result.failures[1].detail
        assert arena.play(COOPERATE, COOPERATE, seed=0).moves == ("C", "C")


def test_memory_limit_and_worker_recovery():
    allocation = bot("""
        blocks = []
        while True:
            blocks.append("x" * 900000)
    """)
    with Arena(limits=SandboxLimits(memory_bytes=64 * 1024**2)) as arena:
        result = arena.play(allocation, COOPERATE, seed=0)
        assert result.moves == ("D", "C")
        assert result.failures[0].reason == "memory"
        if sys.platform == "darwin":
            assert "RSS" in result.failures[0].detail
        assert result.failures[1] is None
        assert arena.play(COOPERATE, DEFECT, seed=0).payoffs == (0, 5)


def test_huge_single_allocation_is_bounded(arena):
    result = arena.play(bot('return "x" * 1000000000'), COOPERATE, seed=0)
    assert result.moves == ("D", "C")
    assert result.failures[0].reason == "memory"


def test_reuses_worker_and_clears_environment(arena, monkeypatch):
    from acausal.arena.sandbox import SandboxWorker

    monkeypatch.setenv("ACAUSAL_WORKER_PROBE", "parent-only")
    with SandboxWorker(arena.limits) as worker:
        worker.start()
        pid = worker.pid
        assert pid != os.getpid()
        assert worker.environment_empty
        assert worker.decide(COOPERATE, DEFECT, 0, 0, 0)["move"] == "C"
        assert worker.decide(DEFECT, COOPERATE, 0, 0, 0)["move"] == "D"
        assert worker.pid == pid


def test_worker_os_limits_deny_new_file_and_socket_descriptors():
    import acausal

    script = """
import os
import socket
import sys

sys.path.insert(0, sys.argv[1])
from acausal.arena._worker import _seal_process

_seal_process(128 * 1024**2)
for acquire in (lambda: open(os.devnull, "rb"), socket.socket):
    try:
        acquire().close()
    except OSError as exc:
        print(exc.errno)
    else:
        raise AssertionError("obtained a new descriptor")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            script,
            str(Path(acausal.__file__).resolve().parents[1]),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
        env={},
    )
    assert result.stdout.splitlines() == [str(errno.EMFILE), str(errno.EMFILE)]


def test_large_identifier_is_reported_as_rejected(arena):
    result = arena.play(bot(f"return {'α' * 8000}()"), COOPERATE)
    assert result.moves == ("D", "C")
    assert result.failures[0].reason == "rejected"
    assert "call to" in result.failures[0].detail


def test_public_bot_language_accepts_annotations_and_source_checks(arena):
    source = bot("""
        header, decision = opp.splitlines()
        entries = {"header": header}
        assert isinstance(entries.get("header"), (str, int))
        lengths = sorted((len(header), len(decision)))
        return "C" if sum(lengths) > max(lengths) else "D"
    """).replace("me, opp, sim, rng):", "me: str, opp: str, sim, rng) -> str:")
    opponent = COOPERATE.replace('return "C"', "return 'C'  # кооперация")
    validate_source(source)
    assert arena.play(source, opponent).moves == ("C", "C")


def test_oracle_passes_sources_in_order_and_runs_first_bot_only(arena):
    first = bot("""
        assert me != opp
        assert "first" in me
        assert opp.endswith("# second")
        return "C"
        # first
    """)
    second = bot("""
        return 1 / 0
        # second
    """).rstrip()
    left = bot("return sim(opp, " + repr(second) + ")")
    result = arena.play(left, first, seed=0)
    assert result.moves == ("C", "D")
    assert result.failures[0] is None
    assert result.failures[1].reason == "exception"
    assert result.sim_calls == (1, 0)


def test_oracle_wasteful_opponent_does_not_starve_eps_fair():
    wasteful_cooperator = spend_budget("C")
    with Arena(sim_budget=3) as arena:
        baseline = arena.play(COOPERATE, EPS_FAIR, seed=0)
        result = arena.play(wasteful_cooperator, EPS_FAIR, seed=0)
    assert baseline.moves == result.moves == ("C", "C")
    assert result.failures == (None, None)
    assert baseline.sim_calls == (0, 1)
    assert result.sim_calls == (3, 3)


def test_oracle_independent_budgets_mirror_deterministic_matches():
    wasteful_defector = spend_budget("D")
    check = bot(f'return "C" if sim({COOPERATE!r}, me) == "C" else "D"')
    with Arena(sim_budget=1) as arena:
        result = arena.play(wasteful_defector, check, seed=0)
        swapped = arena.play(check, wasteful_defector, seed=0)
    assert result.moves == ("D", "C")
    assert result.payoffs == (5, 0)
    assert result.failures == swapped.failures == (None, None)
    assert result.sim_calls == (1, 1)
    assert swapped.moves == result.moves[::-1]
    assert swapped.payoffs == result.payoffs[::-1]
    assert swapped.sim_calls == result.sim_calls[::-1]


def test_oracle_default_eps_fair_self_cooperation(arena):
    mutual_cooperation = 0
    sample_size = 400
    for seed in range(sample_size):
        result = arena.play(EPS_FAIR, EPS_FAIR, seed=seed)
        assert result.failures == (None, None)
        mutual_cooperation += result.moves == ("C", "C")
    assert mutual_cooperation / sample_size >= 0.9


@pytest.mark.parametrize(("budget", "depth", "used"), [(0, 8, 0), (3, 8, 3), (10, 2, 2)])
def test_mutual_simulation_terminates(budget, depth, used):
    with Arena(sim_budget=budget, max_depth=depth) as arena:
        result = arena.play(FAIR, FAIR, seed=1)
    assert result.moves == ("D", "D")
    assert result.failures == (None, None)
    assert result.sim_calls == (used, used)


def test_oracle_handles_invalid_simulated_bot(arena):
    invalid = bot("return 1 / 0")
    probe = bot(f'return "C" if sim({invalid!r}, me) == "D" else "D"')
    result = arena.play(probe, COOPERATE, seed=0)
    assert result.moves == ("C", "C")
    assert result.failures == (None, None)
    assert result.sim_calls == (1, 0)


def test_per_player_simulation_counts_survive_worker_restart():
    left = bot(f"""
        sim({COOPERATE!r}, me)
        while True:
            pass
    """)
    right = bot(f'return "C" if sim({COOPERATE!r}, me) == "C" else "D"')
    with Arena(sim_budget=1, limits=SandboxLimits(cpu_seconds=0.1)) as arena:
        result = arena.play(left, right, seed=10)
    assert result.moves == ("D", "C")
    assert result.failures[0].reason == "timeout"
    assert result.failures[1] is None
    assert result.sim_calls == (1, 1)


def test_large_iterable_cannot_extend_a_list_in_one_operation(arena):
    source = bot("""
        values = []
        values += range(1000000000)
        return "C"
    """)
    result = arena.play(source, COOPERATE)
    assert result.moves == ("D", "C")
    assert result.failures[0].reason == "exception"
    assert "TypeError" in result.failures[0].detail


@pytest.mark.parametrize(
    "original",
    [
        COOPERATE,
        bot("""
            number = rng.randint(0, 9)
            for increment in range(3):
                number += increment
            return "C" if number % 2 == 0 else "D"
        """),
        bot("""
            prefix = "def decide"
            found = opp.startswith(prefix)
            if found:
                answer = sim(opp, me)
                return "D" if answer is None else answer
            return "D"
        """),
    ],
)
def test_perturbation_changes_bytes_preserving_behavior(arena, original):
    rewritten = perturb_source(original)
    assert rewritten != original
    assert "if False:" in rewritten
    for other in (COOPERATE, DEFECT, RANDOM):
        for seed in range(9):
            old = arena.play(original, other, seed=seed)
            new = arena.play(rewritten, other, seed=seed)
            assert old == new
            assert new.failures == (None, None)


def test_perturbation_renames_locals_and_handles_name_collisions(arena):
    original = bot("""
        local = len(opp)
        v_0 = local + 1
        return "C" if v_0 > local else "D"
    """)
    rewritten = perturb_source(original)
    assert "local" not in rewritten
    assert arena.play(rewritten, COOPERATE, seed=1).moves == ("C", "C")
