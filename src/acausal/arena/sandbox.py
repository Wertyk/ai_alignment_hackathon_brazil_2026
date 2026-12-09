"""Start and supervise an isolated, reusable decision worker."""

import ctypes
import json
import math
import os
import select
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ._policy import RejectedSource, validate_source

__all__ = ["RejectedSource", "SandboxLimits", "validate_source"]

_BOOTSTRAP = (
    "import runpy, sys; sys.path.insert(0, sys.argv[1]); "
    "runpy.run_module('acausal.arena._worker', run_name='__main__')"
)
_RSS_POLL_SECONDS = 0.003
_STARTUP_SECONDS = 5
_FRAME_BYTES = 4096
_PROC_PIDTASKINFO = 4
_SIM_FRAME = b"+"


@dataclass(frozen=True)
class SandboxLimits:
    cpu_seconds: float = 0.3
    wall_seconds: float = 1.0
    memory_bytes: int = 128 * 1024**2

    def __post_init__(self):
        if not math.isfinite(self.cpu_seconds) or self.cpu_seconds <= 0:
            raise ValueError("cpu_seconds must be finite and positive")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0:
            raise ValueError("wall_seconds must be finite and positive")
        if type(self.memory_bytes) is not int or self.memory_bytes < 32 * 1024**2:
            raise ValueError("memory_bytes must be an integer of at least 32 MiB")


def _rss_reader():
    if sys.platform == "darwin":
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        pidinfo = libproc.proc_pidinfo
        pidinfo.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        )
        pidinfo.restype = ctypes.c_int
        # The leading fields of Darwin's proc_taskinfo are virtual and resident size.
        taskinfo = (ctypes.c_uint64 * 32)()

        def macos_rss(pid):
            size = pidinfo(
                pid, _PROC_PIDTASKINFO, 0, ctypes.byref(taskinfo), ctypes.sizeof(taskinfo)
            )
            if size < 2 * ctypes.sizeof(ctypes.c_uint64):
                raise OSError("proc_pidinfo could not read worker RSS")
            return taskinfo[1]

        return macos_rss

    if sys.platform.startswith("linux"):
        page_size = os.sysconf("SC_PAGE_SIZE")

        def linux_rss(pid):
            with open(f"/proc/{pid}/statm", "rb") as stats:
                return int(stats.read().split()[1]) * page_size

        return linux_rss
    raise RuntimeError("arena worker requires macOS or Linux")


class _WorkerError(RuntimeError):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


class SandboxWorker:
    def __init__(self, limits):
        self.limits = limits
        self._process = None
        self._buffer = bytearray()
        self._rss = _rss_reader()
        self.environment_empty = False

    @property
    def pid(self):
        return self._process.pid if self._process is not None else None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def start(self):
        if self._process is not None:
            return
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                _BOOTSTRAP,
                str(Path(__file__).resolve().parents[2]),
                str(self.limits.memory_bytes),
                str(self.limits.cpu_seconds),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
            close_fds=True,
            bufsize=0,
        )
        try:
            os.set_blocking(self._process.stdin.fileno(), False)
            ready = json.loads(self._read_frame(time.monotonic() + _STARTUP_SECONDS))
            self.environment_empty = ready["environment_empty"]
            if not self.environment_empty:
                raise RuntimeError("worker started with a nonempty environment")
        except Exception:
            self.close()
            raise

    def close(self):
        process = self._process
        if process is not None:
            self._process = None
            self._buffer.clear()
            process.kill()
            process.stdin.close()
            process.stdout.close()
            process.wait()

    def _exited(self, unavailable="worker closed its response pipe"):
        process = self._process
        try:
            status = process.wait(timeout=0.02)
        except subprocess.TimeoutExpired:
            return _WorkerError("exception", unavailable)
        if status in (-signal.SIGPROF, -signal.SIGXCPU):
            return _WorkerError("timeout", "CPU limit exceeded")
        return _WorkerError("exception", f"worker exited with status {status}")

    def _read_frame(self, deadline):
        process = self._process
        fd = process.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerError("timeout", "wall time limit exceeded")
            try:
                if self._rss(process.pid) > self.limits.memory_bytes:
                    raise _WorkerError("memory", "worker RSS exceeded memory limit")
            except OSError:
                raise self._exited("worker RSS could not be monitored") from None

            newline = self._buffer.find(b"\n")
            if newline != -1:
                raw = self._buffer[:newline]
                del self._buffer[: newline + 1]
                return raw
            if len(self._buffer) >= _FRAME_BYTES:
                raise _WorkerError("exception", "oversized worker response")

            readable, _, _ = select.select([fd], [], [], min(remaining, _RSS_POLL_SECONDS))
            if readable:
                chunk = os.read(fd, _FRAME_BYTES)
                if not chunk:
                    raise self._exited()
                self._buffer.extend(chunk)

    def _write_request(self, request, deadline):
        fd = self._process.stdin.fileno()
        pending = memoryview(request)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [fd], [], max(remaining, 0))[1]:
                raise _WorkerError("timeout", "wall time limit exceeded")
            try:
                pending = pending[os.write(fd, pending) :]
            except BlockingIOError:
                continue

    def _failed_decision(self, error, calls):
        self._process.kill()
        # A limit can fire while already recorded calls are still in the pipe.
        queued = self._buffer + self._process.stdout.read()
        calls += sum(line == _SIM_FRAME for line in queued.splitlines())
        self.close()
        return {"move": "D", "reason": error.reason, "detail": str(error), "calls": calls}

    def decide(self, source, opponent, seed, budget, depth, *, ctx=0):
        self.start()
        request = (
            json.dumps(
                {
                    "source": source,
                    "opponent": opponent,
                    "seed": seed,
                    "budget": budget,
                    "depth": depth,
                    "ctx": ctx,
                }
            ).encode()
            + b"\n"
        )
        calls = 0
        try:
            deadline = time.monotonic() + self.limits.wall_seconds
            self._write_request(request, deadline)
            while True:
                frame = self._read_frame(deadline)
                if frame != _SIM_FRAME:
                    result = json.loads(frame)
                    break
                calls += 1
        except BrokenPipeError:
            return self._failed_decision(self._exited(), calls)
        except _WorkerError as error:
            return self._failed_decision(error, calls)

        if result["reason"] == "memory":
            self.close()
        return {**result, "calls": calls}
