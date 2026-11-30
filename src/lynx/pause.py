"""Indexing that steps aside while the machine measures something.

While the file LYNX_PAUSE_FILE names exists, indexing waits at its next step:
between two ONNX runs of the embedder, between two files of a graph build. A
game measuring its frames, a benchmark or a meeting gets the machine back
within seconds, and the work goes on when the file is gone. Only the threads
that index wait (`pausable`: a build, a watcher's re-index): the searches and
graph queries a server answers meanwhile go on as usual.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import time

PAUSE_POLL_SECONDS = 5.0
_pausable = threading.local()


@contextlib.contextmanager
def pausable():
    """Calls to `wait_while_paused` made in this thread wait while
    LYNX_PAUSE_FILE exists."""
    before = getattr(_pausable, "on", False)
    _pausable.on = True
    try:
        yield
    finally:
        _pausable.on = before


class Paused(Exception):
    """Raised by `check_paused`: a step that holds what others wait for (the
    lexical index a search needs) gives it up while a measurement runs, and
    starts again once it is over."""


def check_paused() -> None:
    """Raise `Paused` while the file LYNX_PAUSE_FILE names exists. For a step
    that cannot wait where it is; it is passed only by those that may stop."""
    path = os.environ.get("LYNX_PAUSE_FILE", "").strip()
    if path and os.path.exists(path):
        raise Paused(path)


def wait_while_paused(tag: str = "rag") -> None:
    path = os.environ.get("LYNX_PAUSE_FILE", "").strip()
    if not path or not getattr(_pausable, "on", False) or not os.path.exists(path):
        return
    print(f"[{tag}] indexing paused while {path} exists", file=sys.stderr, flush=True)
    while os.path.exists(path):
        time.sleep(PAUSE_POLL_SECONDS)
    print(f"[{tag}] indexing resumed", file=sys.stderr, flush=True)
