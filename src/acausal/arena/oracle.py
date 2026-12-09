"""A bounded simulation executes just the first player's decision."""

from functools import lru_cache

from ._policy import MAX_SOURCE_BYTES, RejectedSource, compile_bot, load_bot, source_fits


@lru_cache(maxsize=128)
def _program(source):
    try:
        return compile_bot(source)
    except RejectedSource as exc:
        return str(exc)


class SimulationOracle:
    def __init__(self, rng, budget, max_depth, record_call, *, ctx=0):
        self.rng = rng
        self.remaining = budget
        self.max_depth = max_depth
        self.record_call = record_call
        self.ctx = ctx

    def _sim(self, first, second, depth):
        if self.remaining == 0 or depth >= self.max_depth:
            return None
        if type(first) is not str or type(second) is not str:
            raise TypeError("sim expects two source strings")
        self.remaining -= 1
        self.record_call()
        move, _, _ = self.decide(first, second, depth + 1)
        return move

    def decide(self, source, opponent, depth=0):
        if not source_fits(source):
            return "D", "rejected", f"source must be UTF-8 and at most {MAX_SOURCE_BYTES} bytes"
        program = _program(source)
        if isinstance(program, str):
            return "D", "rejected", program

        def sim(first, second):
            return self._sim(first, second, depth)

        try:
            # rng is only accessible through guarded method calls after lowering.
            bot = load_bot(program, self.rng)
            args = (source, opponent, sim, None)
            if bot.__code__.co_argcount == 5:
                args = (*args, self.ctx)
            move = bot(*args)
        except MemoryError:
            # The root must fail if any operation exceeds the resource limit.
            raise
        except Exception as exc:  # noqa: BLE001 - boundary around a bot decision
            return "D", "exception", type(exc).__name__
        if type(move) is not str or move not in ("C", "D"):
            return "D", "exception", "decide must return C or D"
        return move, None, None
