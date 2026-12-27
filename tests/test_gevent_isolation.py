"""gevent must not mix conversations or freeze the worker.

Under gevent all requests share one thread, so two things that are harmless
under gthread turn into bugs: the import-time threading.local in
dialects/responses.py stays a per-OS-thread local, and overlapping stored
requests overwrite each other's pending transcript — A's reply id then holds
B's conversation; and module-level threading.Lock objects stay native, so
a greenlet that waits while holding one freezes the only thread.

(a) boots real gunicorn+gevent against a fake upstream: two overlapping
stored /v1/responses with different texts, many rounds; each reply and each
stored record must hold only its own text.
(b) in a fresh interpreter started as the server entrypoint, every
module-level Lock and local of llmproxy must be gevent's type; started any
other way, they stay native (gthread keeps running unpatched).
(c) the (a) server's stderr must not contain MonkeyPatchWarning.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
ROUNDS = 12
UPSTREAM_DELAY = 0.25


class _Fake(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
    allow_reuse_address = True


class _Upstream(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            body = json.dumps({"data": [{"id": "free-model",
                                         "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length)
        try:
            msgs = json.loads(raw or b"{}").get("messages", [])
        except Exception:
            msgs = []
        text = ""
        for m in msgs:
            c = m.get("content")
            if isinstance(c, str):
                text += c + " "
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        text += p["text"] + " "
        time.sleep(UPSTREAM_DELAY)
        body = json.dumps({
            "id": "chatcmpl-fake", "object": "chat.completion",
            "created": 1, "model": "free-model",
            "choices": [{"index": 0,
                         "message": {"role": "assistant",
                                     "content": "ECHO:" + text[:300]},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5,
                      "total_tokens": 10},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(port: int, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models",
                         timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError("gevent server never came up")
        time.sleep(0.5)


def _post(port: int, text: str) -> dict:
    req = Request(f"http://127.0.0.1:{port}/v1/responses",
                  data=json.dumps({"model": "fakeprov/free-model",
                                   "input": text}).encode(),
                  headers={"Content-Type": "application/json"},
                  method="POST")
    with urlopen(req, timeout=60) as r:
        return json.load(r)


def _post_followup(port: int, rid: str, text: str) -> dict:
    req = Request(f"http://127.0.0.1:{port}/v1/responses",
                  data=json.dumps({"model": "fakeprov/free-model",
                                   "previous_response_id": rid,
                                   "input": text}).encode(),
                  headers={"Content-Type": "application/json"},
                  method="POST")
    with urlopen(req, timeout=60) as r:
        return json.load(r)


def _get(port: int, rid: str) -> dict:
    with urlopen(f"http://127.0.0.1:{port}/v1/responses/{rid}",
                 timeout=30) as r:
        return json.load(r)


def _get_opt(port: int, rid: str) -> dict:
    """GET that reports a missing record instead of raising.

    Without the entrypoint patch the second overlapping remember finds
    cleared pending state and stores nothing, so the id 404s — that missing
    record IS the mixing signal, and the text assertions below fail on it
    cleanly.
    """
    from urllib.error import HTTPError

    try:
        return _get(port, rid)
    except HTTPError as e:
        if e.code == 404:
            return {"_missing": True, "id": rid}
        raise


def _boot_gevent_server(cfg: Path, state_dir: Path, port: int,
                        log_path: Path) -> subprocess.Popen:
    env = dict(__import__("os").environ)
    env["LLMPROXY_STATE_DIR"] = str(state_dir)
    logf = open(log_path, "w")
    srv = subprocess.Popen(
        [sys.executable, "-m", "llmproxy", "--config", str(cfg),
         "--port", str(port), "--log-level", "ERROR"],
        cwd=REPO, stdout=logf, stderr=subprocess.STDOUT, env=env)
    srv._logf = logf  # type: ignore[attr-defined]
    return srv


def _make_config(path: Path, fake_port: int) -> None:
    cfg = {
        "providers": {"fakeprov": {
            "base_url": f"http://127.0.0.1:{fake_port}/v1",
            "api_key": "fake-key-for-test-only",
            "model_filter": None}},
        "believed_free": ["fakeprov/free-model"],
        "model_reasoning": {"fakeprov/free-model": "standard"},
        "free_limits": {},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 0,
                   "log_level": "ERROR", "request_timeout": 30,
                   "stream_timeout": 60, "workers": 1,
                   "worker_class": "gevent", "threads": 64,
                   "store_responses": True, "store_responses_for": [],
                   "log_dir": None},
    }
    path.write_text(json.dumps(cfg))


def test_overlapping_stored_responses_keep_their_own_text(tmp_path):
    """Two overlapping stored turns must not trade transcripts."""
    import os

    fake = _Fake(("127.0.0.1", 0), _Upstream)
    fake_port = fake.server_address[1]
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    cfg = tmp_path / "config.json"
    _make_config(cfg, fake_port)
    port = _free_port()
    os.environ["LLMPROXY_CONFIG"] = str(cfg)
    srv = _boot_gevent_server(cfg, tmp_path / "state", port,
                              tmp_path / "server.log")
    try:
        _wait_ready(port)
        for rnd in range(ROUNDS):
            mk = lambda tag, _r=rnd: f"{tag}-{_r}-" + tag * 60  # noqa: E731
            a_text, b_text = mk("ALPHA"), mk("BETA")
            with ThreadPoolExecutor(max_workers=2) as pool:
                ra, rb = list(pool.map(lambda t: _post(port, t),
                                       [a_text, b_text]))
            ea = _get_opt(port, ra["id"])
            eb = _get_opt(port, rb["id"])
            assert "_missing" not in ea, f"round {rnd}: A not stored"
            assert "_missing" not in eb, f"round {rnd}: B not stored"
            # A follow-up resends the STORED transcript upstream; the fake
            # echoes what it receives, so the echo proves whose transcript
            # each id really holds.
            fa = json.dumps(_post_followup(port, ra["id"], "continue A"))
            fb = json.dumps(_post_followup(port, rb["id"], "continue B"))
            assert a_text[:40] in fa, f"round {rnd}: A follow-up lost A"
            assert b_text[:40] not in fa, f"round {rnd}: A continues B"
            assert b_text[:40] in fb, f"round {rnd}: B follow-up lost B"
            assert a_text[:40] not in fb, f"round {rnd}: B continues A"
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
        srv._logf.close()  # type: ignore[attr-defined]
        fake.shutdown()
        os.environ.pop("LLMPROXY_CONFIG", None)
    log = (tmp_path / "server.log").read_text()
    assert "MonkeyPatchWarning" not in log


def _walk_script(argv0: str) -> str:
    return (
        "import sys, _thread\n"
        # threading.Lock is a function on 3.12, a type only from 3.13: take
        # the native types before the llmproxy import (which patches).
        "LOCK = type(_thread.allocate_lock())\n"
        "LOCAL = _thread._local\n"
        f"sys.argv = [{argv0!r}]\n"
        "import llmproxy.__main__\n"
        "import llmproxy.server, llmproxy.state, llmproxy.admin\n"
        "import llmproxy.usage, llmproxy.dialects.responses\n"
        "native = []\n"
        "seen = set()\n"
        "for _mod in list(sys.modules.values()):\n"
        "    if getattr(_mod, '__name__', '').startswith('llmproxy.'):\n"
        "        for _k, _v in vars(_mod).items():\n"
        "            if id(_v) in seen:\n"
        "                continue\n"
        "            seen.add(id(_v))\n"
        "            _m = type(_v).__module__\n"
        "            if isinstance(_v, LOCK)"
        " and not _m.startswith('gevent'):\n"
        "                native.append(f'{_mod.__name__}.{_k} Lock')\n"
        "            if isinstance(_v, LOCAL)"
        " and not _m.startswith('gevent'):\n"
        "                native.append(f'{_mod.__name__}.{_k} local')\n"
        "print('NATIVE:' + repr(native))\n"
    )


def _run_walker(argv0: str, cfg: Path, env: dict) -> list:
    proc = subprocess.run(
        [sys.executable, "-c", _walk_script(argv0)],
        cwd=REPO, capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    (line,) = [ln for ln in proc.stdout.splitlines()
               if ln.startswith("NATIVE:")]
    import ast as _ast
    return _ast.literal_eval(line[len("NATIVE:"):])


def test_worker_primitive_types_follow_entrypoint(tmp_path):
    """Entrypoint import patches every lock/local; anything else does not."""
    import os

    cfg = tmp_path / "config.json"
    _make_config(cfg, 1)
    env = dict(os.environ)
    env["LLMPROXY_CONFIG"] = str(cfg)
    gevent_natives = _run_walker("llmproxy", cfg, env)
    assert gevent_natives == [], f"native primitives under gevent: {gevent_natives}"
    plain_natives = _run_walker("not-the-server", cfg, env)
    assert any("Lock" in n for n in plain_natives), (
        "expected native locks when not started as the server")
    assert any("local" in n for n in plain_natives), (
        "expected a native local when not started as the server")