"""Writing a file so that a reader never sees it half-written, and one writer at a time."""

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def replacing(path: str | Path) -> Iterator[Path]:
    """
    A temporary path next to ``path``, moved onto ``path`` once the block succeeds.

    Write the file to the path this yields. ``os.replace`` is atomic on one
    filesystem, so another process reading ``path`` sees the old file or the new one,
    never part of one, and a write that fails or is killed leaves the old file as it
    was. The temporary file is removed if the block raises. A ``path`` that is a
    symlink keeps it: the file it points to is the one replaced.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> target = Path(tempfile.mkdtemp()) / "events.csv"
    >>> with replacing(target) as tmp:
    ...     _ = tmp.write_text("start,end")
    >>> target.read_text()
    'start,end'
    """
    # through a symlink to its target, so the link stays a link
    path = Path(path).resolve()
    # hidden, and not ending in the target's suffix, so a glob for the real files skips it
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def locked(path: str | Path) -> Iterator[None]:
    """
    Hold an exclusive lock on ``<path>.lock`` for the block.

    Processes on one or several nodes that lock the same ``path`` run the block one at
    a time; the lock is released when the block ends or the process dies. The folder
    of ``path`` must exist. The lock file is left behind, empty. Needs Linux or macOS
    (``fcntl``).

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> target = Path(tempfile.mkdtemp()) / "events.csv"
    >>> with locked(target):
    ...     _ = target.write_text("start,end")
    >>> target.read_text()
    'start,end'
    """
    import fcntl  # Linux and macOS only; the readers import this module on Windows too

    path = Path(path)
    with open(path.with_name(path.name + ".lock"), "a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)
