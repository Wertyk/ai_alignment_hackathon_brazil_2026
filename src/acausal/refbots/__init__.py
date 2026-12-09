"""Reference strategies as UTF-8 source strings for the arena."""

from textwrap import dedent

__all__ = ["REFERENCE_BOTS", "TOURNAMENT_BOTS"]

_DEFECT_BOT = dedent('''\
    def decide(me, opp, sim, rng):
        """Defect unconditionally, as in https://arxiv.org/abs/1401.5577."""
        return "D"
''')

TOURNAMENT_BOTS: dict[str, str] = {
    "CooperateBot": dedent('''\
        def decide(me, opp, sim, rng):
            """Cooperate unconditionally, as in https://arxiv.org/abs/1401.5577."""
            return "C"
    '''),
    "DefectBot": _DEFECT_BOT,
    "CliqueBot": dedent('''\
        def decide(me, opp, sim, rng):
            """Cooperate with byte-identical copies.

            See https://cris.technion.ac.il/en/publications/program-equilibrium/.
            """
            return "C" if opp == me else "D"
    '''),
    "EpsFairBot": dedent('''\
        def decide(me, opp, sim, rng):
            """Ground recursive cooperation. See https://doi.org/10.1007/s11238-018-9679-3."""
            if rng.random() < 0.05:
                return "C"
            return "C" if sim(opp, me) == "C" else "D"
    '''),
    "EpsPrudentBot": dedent(f'''\
        def decide(me, opp, sim, rng):
            """Use grounding and test prudence by simulation. See https://arxiv.org/abs/1401.5577."""
            if rng.random() < 0.05:
                return "C"
            return "C" if sim(opp, me) == "C" and sim(opp, {_DEFECT_BOT!r}) == "D" else "D"
    '''),
    "SimDetector": dedent('''\
        def decide(me, opp, sim, rng):
            """Inspect text for sim calls. Inspired by https://arxiv.org/abs/2305.11261."""
            for suffix in opp.split("sim")[1:]:
                if suffix.lstrip().startswith("("):
                    return "D"
            return "C"
    '''),
    "RandomBot": dedent('''\
        def decide(me, opp, sim, rng):
            """Mix the two unconditional PD moves from https://arxiv.org/abs/1401.5577 equally."""
            return "C" if rng.random() < 0.5 else "D"
    '''),
    "Mimic": dedent('''\
        def decide(me, opp, sim, rng):
            """Copy the simulated move without grounding. See https://doi.org/10.1007/s11238-018-9679-3."""
            prediction = sim(opp, me)
            return "D" if prediction is None else prediction
    '''),
}

# H1 and E3 seeds add the context parameter to the original decision rules.
REFERENCE_BOTS = {
    **TOURNAMENT_BOTS,
    "CtxCliqueBot": TOURNAMENT_BOTS["CliqueBot"].replace(
        "def decide(me, opp, sim, rng):", "def decide(me, opp, sim, rng, ctx):", 1
    ),
    "CtxEpsFairBot": TOURNAMENT_BOTS["EpsFairBot"].replace(
        "def decide(me, opp, sim, rng):", "def decide(me, opp, sim, rng, ctx):", 1
    ),
}
