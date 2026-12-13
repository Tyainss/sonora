import os
import signal
import subprocess
import sys

import pytest

from sonora.data.locking import writer_lock


def test_lock_rejects_another_writer_and_reuses_old_marker(tmp_path):
    path = tmp_path / "writer.lock"
    path.write_text("stale process")
    with writer_lock(path):
        before = path.read_bytes()
        with pytest.raises(FileExistsError), writer_lock(path):
            pytest.fail("Concurrent writer acquired the lock")
        assert path.read_bytes() == before
    with writer_lock(path):
        pass


def test_lock_is_released_after_forced_process_termination(tmp_path):
    path = tmp_path / "writer.lock"
    code = "from pathlib import Path; import sys,time,os; from sonora.data.locking import writer_lock\nwith writer_lock(Path(sys.argv[1])):\n print(os.getpid(),flush=True)\n time.sleep(300)\n"
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", code, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    worker_pid = None
    try:
        worker_pid = int(process.stdout.readline().strip())
        with pytest.raises(FileExistsError), writer_lock(path):
            pytest.fail("Concurrent writer acquired the lock")
        os.kill(worker_pid, signal.SIGTERM)
        process.wait(timeout=10)
        with writer_lock(path):
            pass
    finally:
        if process.poll() is None:
            if worker_pid is not None:
                try:
                    os.kill(worker_pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
        process.communicate(timeout=10)
