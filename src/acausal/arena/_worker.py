"""Private subprocess entry point. The protocol carries JSON values only."""

import json
import math
import os
import random
import resource
import signal
import sys

# The parser normalises non-ASCII identifiers with unicodedata and imports it lazily. Where it is
# a shared library (Linux builds) it must be loaded before RLIMIT_NOFILE drops to 0, or parsing
# such a bot crashes the worker instead of rejecting the bot.
import unicodedata  # noqa: F401

from .oracle import SimulationOracle


def _send(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _record_call():
    sys.stdout.write("+\n")
    sys.stdout.flush()


def _cpu_limit(seconds):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    soft = math.ceil(usage.ru_utime + usage.ru_stime + seconds)
    resource.setrlimit(resource.RLIMIT_CPU, (min(soft, hard) if hard >= 0 else soft, hard))
    # The kernel's profiling timer accounts for user and system CPU time.
    signal.setitimer(signal.ITIMER_PROF, seconds)


def _seal_process(memory_bytes):
    # CPython may initialize locale variables even when exec receives an empty env.
    os.environ.clear()
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    for limit_signal in (signal.SIGPROF, signal.SIGXCPU):
        signal.signal(limit_signal, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGPROF, signal.SIGXCPU))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Keep only the already-open standard streams. Neither open nor socket can
    # allocate a file descriptor after this point.
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))


def main():
    memory_bytes, cpu_seconds = int(sys.argv[2]), float(sys.argv[3])
    _seal_process(memory_bytes)
    _send({"environment_empty": not os.environ})

    for line in sys.stdin:
        request = json.loads(line)
        oracle = SimulationOracle(
            random.Random(request["seed"]),
            request["budget"],
            request["depth"],
            _record_call,
            ctx=request["ctx"],
        )
        _cpu_limit(cpu_seconds)
        try:
            move, reason, detail = oracle.decide(request["source"], request["opponent"])
        except MemoryError:
            move, reason, detail = "D", "memory", "allocation exceeded the bot memory limit"
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
        _send({"move": move, "reason": reason, "detail": detail[:240] if detail else None})


if __name__ == "__main__":
    main()
