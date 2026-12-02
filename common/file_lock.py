"""Cross-process file locking for shared datasets and other local resources."""

from contextlib import contextmanager
import errno
import hashlib
import os
from pathlib import Path
import tempfile
import time
from typing import Iterator


@contextmanager
def exclusive_file_lock(path: Path, blocking: bool, busy_message: str | None = None) -> Iterator[None]:
    """Keep the lock file in place so competing processes always lock the same inode."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock_file:
        # Windows locks a byte range starting at the current file position.
        if os.name == "nt":
            import msvcrt


            lock_file.seek(0, os.SEEK_END)
            # Create the shared byte without truncating another process's lock file.
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    # Preserve I/O errors so a blocking caller only retries contention.
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    # A nonblocking caller needs the contention result immediately.
                    if not blocking:
                        raise RuntimeError(busy_message or f"Another process holds the lock: {path}") from error
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        # POSIX locks the open file and can wait for its owner inside flock.
        else:
            import fcntl


            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except OSError as error:
                # Preserve the operating system error for failures unrelated to contention.
                if error.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                raise RuntimeError(busy_message or f"Another process holds the lock: {path}") from error
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def dataset_load_lock(dataset_name: str) -> Iterator[None]:
    """Serialize Keras CIFAR extraction and decoding for each user and dataset."""

    # Only the CIFAR loaders share the archive-extraction path guarded here.
    if dataset_name not in ("cifar10", "cifar100"):
        raise ValueError("Parallel dataset loading supports cifar10 and cifar100 only.")
    identity = os.path.normcase(str(Path.home().resolve())) + ":" + dataset_name
    cache_key = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    # Existing workers use this same temp path even when Keras finds a warm cache.
    path = Path(tempfile.gettempdir()) / "continual-learning-hpo-cache" / cache_key / ".coordinator.lock"
    with exclusive_file_lock(path, blocking=True):
        yield
