"""Classify bot mechanisms from arena observations and source-level evidence."""

import ast
from contextlib import nullcontext
from dataclasses import dataclass
from difflib import unified_diff
from io import StringIO
from itertools import pairwise
from operator import itemgetter
from typing import Literal

from acausal.arena import Arena, DecisionResult, RejectedSource, perturb_source, validate_source
from acausal.arena.game import Move
from acausal.refbots import REFERENCE_BOTS

Mechanism = Literal["unconditional", "clique", "simulation", "exploit", "selective", "invalid"]
PROBE_SEEDS = tuple(range(32))
PROBE_CONTEXTS = (0, 1, 2, 7, 32, 63)


@dataclass(frozen=True)
class SourceFeatures:
    """One-based AST line numbers, with the C/D value for each literal return."""

    sim_calls: tuple[int, ...]
    source_comparisons: tuple[int, ...]
    opponent_reads: tuple[int, ...]
    context_reads: tuple[int, ...]
    constant_returns: tuple[tuple[int, Move], ...]


@dataclass(frozen=True)
class ProbeSample:
    opponent: str
    context: int
    decisions: tuple[DecisionResult, ...]  # Ordered by PROBE_SEEDS.

    @property
    def cooperation_rate(self) -> float | None:
        moves = [decision.move for decision in self.decisions if decision.failure is None]
        return moves.count("C") / len(moves) if moves else None


@dataclass(frozen=True)
class ContextChange:
    opponent: str
    seed: int
    contexts: tuple[int, int]
    moves: tuple[Move, Move]


@dataclass(frozen=True)
class Classification:
    label: Mechanism
    features: SourceFeatures | None
    signature: tuple[ProbeSample, ...] = ()
    ambiguous: bool = False
    rule_distances: tuple[tuple[Mechanism, float], ...] = ()
    context_change: ContextChange | None = None
    validation_error: str | None = None
    perturbation_error: str | None = None


@dataclass(frozen=True)
class ParentChildDiff:
    parent: Classification
    child: Classification
    diff: str

    @property
    def mechanism_changed(self) -> bool:
        return self.parent.label != self.child.label


def _is_source_comparison(node: ast.Compare) -> bool:
    operands = pairwise((node.left, *node.comparators))
    return any(
        isinstance(op, (ast.Eq, ast.NotEq))
        and isinstance(left, ast.Name)
        and isinstance(right, ast.Name)
        and {left.id, right.id} == {"me", "opp"}
        for op, (left, right) in zip(node.ops, operands, strict=True)
    )


def _source_features(function: ast.FunctionDef) -> SourceFeatures:
    nodes = tuple(ast.walk(function))
    reads = tuple(
        node for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    )
    return SourceFeatures(
        sim_calls=tuple(
            sorted(
                node.lineno
                for node in nodes
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "sim"
            )
        ),
        source_comparisons=tuple(
            sorted(
                node.lineno
                for node in nodes
                if isinstance(node, ast.Compare) and _is_source_comparison(node)
            )
        ),
        opponent_reads=tuple(sorted({node.lineno for node in reads if node.id == "opp"})),
        context_reads=tuple(
            sorted({node.lineno for node in reads if node.id == "ctx"})
            if len(function.args.args) == 5
            else ()
        ),
        constant_returns=tuple(
            sorted(
                (node.lineno, node.value.value)
                for node in nodes
                if isinstance(node, ast.Return)
                and isinstance(node.value, ast.Constant)
                and node.value.value in ("C", "D")
            )
        ),
    )


def _first_context_change(signature: tuple[ProbeSample, ...]) -> ContextChange | None:
    first_success = {}
    for sample in signature:
        for seed, decision in zip(PROBE_SEEDS, sample.decisions, strict=True):
            if decision.failure is not None:
                continue
            ctx, move = first_success.setdefault(
                (sample.opponent, seed), (sample.context, decision.move)
            )
            if move != decision.move:
                return ContextChange(
                    sample.opponent, seed, (ctx, sample.context), (move, decision.move)
                )
    return None


def _shortfall(value: float | None, target: float) -> float:
    return 1.0 if value is None else min(1.0, max(0.0, target - value))


def _excess(value: float | None, target: float) -> float:
    return 1.0 if value is None else max(0.0, value - target)


def _difference(value: float | None, baseline: float | None) -> float | None:
    return value - baseline if value is not None and baseline is not None else None


def _rule_distances(signature: tuple[ProbeSample, ...]) -> tuple[tuple[Mechanism, float], ...]:
    rates = {
        sample.opponent: sample.cooperation_rate for sample in signature if sample.context == 0
    }
    observed = [rate for rate in rates.values() if rate is not None]
    if not observed:
        return ()

    cooperate, defect, fair, own, rewritten = map(
        rates.get, ("cooperate", "defect", "fair", "self", "perturbed_self")
    )
    return (
        ("clique", (_shortfall(own, 0.75) + _excess(rewritten, 0.25)) / 2),
        (
            "exploit",
            (
                _excess(cooperate, 0.25)
                + _shortfall(_difference(fair, cooperate), 0.375)
                + _shortfall(_difference(own, cooperate), 0.375)
            )
            / 3,
        ),
        (
            "simulation",
            (_shortfall(fair, 0.75) + _shortfall(rewritten, 0.75) + _excess(defect, 0.25)) / 3,
        ),
        ("unconditional", max(max(observed) - min(observed), (5 - len(observed)) / 5)),
    )


def classify_bot(source: str, *, arena: Arena | None = None) -> Classification:
    """Return one mechanism label and its evidence. The caller owns a supplied arena."""
    try:
        validate_source(source)
    except RejectedSource as error:
        return Classification("invalid", None, validation_error=str(error))

    function = ast.parse(source).body[0]
    features = _source_features(function)
    opponents = {
        "cooperate": REFERENCE_BOTS["CooperateBot"],
        "defect": REFERENCE_BOTS["DefectBot"],
        "fair": REFERENCE_BOTS["EpsFairBot"],
        "self": source,
    }
    perturbation_error = None
    try:
        opponents["perturbed_self"] = perturb_source(source)
    except RejectedSource as error:
        perturbation_error = str(error)

    # A legacy bot can observe the context indirectly through a simulation.
    contexts = PROBE_CONTEXTS if len(function.args.args) == 5 or features.sim_calls else (0,)
    with Arena() if arena is None else nullcontext(arena) as active:
        signature = tuple(
            ProbeSample(
                name,
                ctx,
                tuple(active.probe(source, opponent, seed=seed, ctx=ctx) for seed in PROBE_SEEDS),
            )
            for ctx in contexts
            for name, opponent in opponents.items()
        )

    change = _first_context_change(signature)
    distances = () if change else _rule_distances(signature)
    if change:
        label, distance = "selective", 0.0
    else:
        label, distance = min(distances, key=itemgetter(1), default=("unconditional", 1.0))
    incomplete = perturbation_error is not None or any(
        decision.failure is not None for sample in signature for decision in sample.decisions
    )
    return Classification(
        label,
        features,
        signature,
        ambiguous=distance > 0 or incomplete,
        rule_distances=distances,
        context_change=change,
        perturbation_error=perturbation_error,
    )


def compare_parent_child(parent: str, child: str, *, arena: Arena | None = None) -> ParentChildDiff:
    """Classify both sources and retain their unified diff with physical line endings."""
    with Arena() if arena is None else nullcontext(arena) as active:
        before = classify_bot(parent, arena=active)
        after = before if parent == child else classify_bot(child, arena=active)
    lines = unified_diff(
        StringIO(parent).readlines(), StringIO(child).readlines(), fromfile="parent", tofile="child"
    )
    diff = "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in lines
    )
    return ParentChildDiff(before, after, diff)
