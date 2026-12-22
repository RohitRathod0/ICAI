"""retrieve.model_load_lock: one holder at a time; a stale lock is taken over."""
import os
import time

import retrieve


def test_lock_is_released_and_stale_lock_taken_over(tmp_path):
    path = tmp_path / "lock"
    with retrieve.model_load_lock(path):
        assert path.exists()
    assert not path.exists()
    path.write_text("12345")
    old = time.time() - retrieve.LOCK_STALE_S - 5
    os.utime(path, (old, old))
    with retrieve.model_load_lock(path, poll=0.01):
        assert path.read_text() == str(os.getpid())
    assert not path.exists()
