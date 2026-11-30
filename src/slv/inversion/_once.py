"""Work one inversion run does once: what two of its steps both need is made the first time."""

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_memo: ContextVar[dict | None] = ContextVar("slv_inversion_run", default=None)


@contextmanager
def one_run() -> Iterator[None]:
    """Hold what :func:`once` makes until the block ends (:func:`~slv.inversion.pipelines.build_problem`)."""
    token = _memo.set({})
    try:
        yield
    finally:
        _memo.reset(token)


def once(key: Hashable, make: Callable[[], Any]) -> Any:
    """
    ``make()`` the first time ``key`` is asked for in a :func:`one_run`, the same result after.

    Outside a run it is just ``make()``. ``key`` names everything the result depends on
    (one run has one config); the result is shared, so a caller must not change it.
    """
    memo = _memo.get()
    if memo is None:
        return make()
    if key not in memo:
        memo[key] = make()
    return memo[key]
