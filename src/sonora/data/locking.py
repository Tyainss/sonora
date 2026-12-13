import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def writer_lock(path: Path):
    """Hold an OS lock that is automatically released when the writer exits."""
    with path.open("a+b") as guard:
        # Keep the locked byte beyond the PID text so diagnostics remain readable.
        guard.seek(4096)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FileExistsError(f"Another writer holds {path.name}") from None
        except PermissionError:
            raise FileExistsError(f"Another writer holds {path.name}") from None
        try:
            guard.seek(0)
            guard.truncate()
            guard.write(f"{os.getpid()}\n".encode())
            guard.flush()
            yield
        finally:
            guard.seek(4096)
            if os.name == "nt":
                msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
