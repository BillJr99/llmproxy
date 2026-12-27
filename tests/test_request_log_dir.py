"""Step 3 (llmproxy-memory-1227): daily request-record files.

server.log_dir, when set, gets one JSON record per request in
requests-YYYY-MM-DD.log: a new file at local midnight, new files mode 0600,
several workers sharing one day file, nothing ever deleted.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path

import pytest

from llmproxy import server as server_mod


@pytest.fixture
def logdir(tmp_path: Path):
    d = tmp_path / "logs"
    d.mkdir()
    yield d
    # Detach any handler this test attached so later tests keep stdout only.
    if server_mod._request_file_handler is not None:
        server_mod.request_logger.removeHandler(server_mod._request_file_handler)
        server_mod._request_file_handler.close()
        server_mod._request_file_handler = None
    server_mod._request_file_dir = server_mod._UNSET


def test_records_land_in_todays_file(logdir):
    server_mod._ensure_request_file_handler({"log_dir": str(logdir)})
    rec = logging.LogRecord("llmproxy.requests", logging.INFO, __file__, 0, '{"a": 1}', (), None)
    server_mod.request_logger.handle(rec)
    day = server_mod._today_str()
    lines = (logdir / f"requests-{day}.log").read_text().splitlines()
    assert lines == ['{"a": 1}']


def test_new_files_are_owner_only(logdir):
    server_mod._ensure_request_file_handler({"log_dir": str(logdir)})
    rec = logging.LogRecord("llmproxy.requests", logging.INFO, __file__, 0, "{}", (), None)
    server_mod.request_logger.handle(rec)
    day = server_mod._today_str()
    mode = stat.S_IMODE(os.stat(logdir / f"requests-{day}.log").st_mode)
    assert mode == 0o600


def test_local_midnight_starts_a_new_file_and_keeps_the_old(logdir, monkeypatch):
    server_mod._ensure_request_file_handler({"log_dir": str(logdir)})
    rec = logging.LogRecord("llmproxy.requests", logging.INFO, __file__, 0, "{\"day\": 1}", (), None)
    server_mod.request_logger.handle(rec)
    first = sorted(logdir.glob("requests-*.log"))
    assert len(first) == 1
    monkeypatch.setattr(server_mod, "_today_str", lambda: "2099-01-02")
    rec2 = logging.LogRecord("llmproxy.requests", logging.INFO, __file__, 0, "{\"day\": 2}", (), None)
    server_mod.request_logger.handle(rec2)
    assert (logdir / "requests-2099-01-02.log").read_text().splitlines() == ["{\"day\": 2}"]
    assert first[0].read_text().splitlines() == ["{\"day\": 1}"]


def test_parallel_first_requests_attach_one_handler(tmp_path):
    """Racing ensures must not orphan a second handler (every record
    would then be written twice).

    Same-dir first requests serialize on the flag anyway; the real race is
    two config states arriving together (a change landing mid-first-batch):
    without the lock both swaps run and the loser's handler stays attached.
    """
    import threading

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    cfgs = [{"log_dir": str(dir_a)}, {"log_dir": str(dir_b)}]
    day = server_mod._today_str()

    def reset():
        for h in [h for h in server_mod.request_logger.handlers
                  if isinstance(h, server_mod._DailyRequestFileHandler)]:
            server_mod.request_logger.removeHandler(h)
            h.close()
        server_mod._request_file_handler = None
        server_mod._request_file_dir = server_mod._UNSET

    def lines_total():
        total = 0
        for d in (dir_a, dir_b):
            p = d / f"requests-{day}.log"
            if p.exists():
                total += len(p.read_text().splitlines())
        return total

    def race_once():
        barrier = threading.Barrier(9)

        def first(cfg):
            barrier.wait(timeout=30)
            server_mod._ensure_request_file_handler(cfg)

        workers = [threading.Thread(target=first, args=(cfgs[i % 2],))
                   for i in range(8)]
        for w in workers:
            w.start()
        barrier.wait(timeout=30)
        for w in workers:
            w.join(timeout=30)

    try:
        # One racing round can get lucky; twenty cannot. Without the lock a
        # round routinely ends with the loser's handler still attached.
        for _ in range(20):
            reset()
            race_once()
            attached = [h for h in server_mod.request_logger.handlers
                        if isinstance(h, server_mod._DailyRequestFileHandler)]
            assert len(attached) == 1
            before = lines_total()
            rec = logging.LogRecord("llmproxy.requests", logging.INFO,
                                    __file__, 0, '{"n": 1}', (), None)
            server_mod.request_logger.handle(rec)
            assert lines_total() - before == 1
    finally:
        reset()


def test_two_writers_share_one_day_file(logdir):
    # Two handler instances stand in for two workers: separate fds, O_APPEND.
    first = server_mod._DailyRequestFileHandler(str(logdir))
    second = server_mod._DailyRequestFileHandler(str(logdir))
    try:
        for text in ("{\"n\": 1}", "{\"n\": 2}", "{\"n\": 3}", "{\"n\": 4}"):
            h = first if hash(text) % 2 else second
            h.emit(logging.LogRecord("llmproxy.requests", logging.INFO, __file__, 0, text, (), None))
        day = server_mod._today_str()
        assert sorted((logdir / f"requests-{day}.log").read_text().splitlines()) == sorted([
            "{\"n\": 1}", "{\"n\": 2}", "{\"n\": 3}", "{\"n\": 4}"])
    finally:
        first.close()
        second.close()


def test_bad_log_dir_is_refused_at_startup(tmp_path):
    with pytest.raises(ValueError, match="not a directory"):
        server_mod.validate_log_dir({"log_dir": str(tmp_path / "missing")})
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(ValueError, match="not a directory"):
        server_mod.validate_log_dir({"log_dir": str(f)})
    server_mod.validate_log_dir({})
    server_mod.validate_log_dir({"log_dir": None})


def test_log_dir_unset_leaves_stdout_only(logdir):
    server_mod._ensure_request_file_handler({})
    assert server_mod._request_file_handler is None
    assert list(logdir.glob("requests-*.log")) == []


def test_emit_writes_one_json_line_end_to_end(logdir, monkeypatch):
    import llmproxy.server as live

    monkeypatch.setattr(live, "load_config",
                        lambda *a, **k: {"server": {"log_dir": str(logdir)}})
    old_level = live.request_logger.level
    live.request_logger.setLevel(logging.INFO)
    try:
        live._emit_request_record(
            200, 12.5, mode="metadata", method="POST", path="/v1/responses",
            request_id="req-1", requested_model="fakeprov/free-model")
    finally:
        live.request_logger.setLevel(old_level)
    day = live._today_str()
    lines = (logdir / f"requests-{day}.log").read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["object"] == "request.record"
    assert record["path"] == "/v1/responses"
    assert record["ts"].endswith("+00:00")
    live._request_file_handler.close()
    live.request_logger.removeHandler(live._request_file_handler)
    live._request_file_handler = None
    live._request_file_dir = live._UNSET
