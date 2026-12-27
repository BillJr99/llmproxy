"""Startup freeze: route-cache work must not starve the worker.

With the gevent worker, 46 providers and ~4000 models, the first requests
all triggered full model-list builds, and every build re-fetched and rebuilt
the route cache hundreds of times (once per virtual-model candidate scan)
without yielding. The event loop never ran: /health went unanswered for tens
of seconds at startup.

The test boots real gunicorn+gevent against a fake with 46 providers x 87
models, fires 4 /v1/models at the cold cache, and samples /health throughout:
every sample must answer in under 0.5 s, and all four lists must arrive.
"""

from __future__ import annotations

import copy
import importlib
import json
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

REPO = Path(__file__).resolve().parents[1]
N_PROVIDERS = 46
N_MODELS = 87
FETCH_DELAY_S = 0.03
HEALTH_BUDGET_S = 0.5


class _Fake(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256
    allow_reuse_address = True


class _Upstream(BaseHTTPRequestHandler):
    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if len(parts) == 3 and parts[2] == "models" and parts[0].startswith("p"):
            time.sleep(FETCH_DELAY_S)
            body = json.dumps({"data": [
                {"id": f"m{i:03d}/v{i % 7}", "object": "model",
                 "context_length": 128000 if i % 3 else None,
                 "supported_parameters": ["tools"] if i % 2 else []}
                for i in range(N_MODELS)]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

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
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError("server never came up")
        time.sleep(0.2)


def _get(port: int, path: str, timeout: float) -> tuple[int, bytes, float]:
    t0 = time.monotonic()
    try:
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.status, r.read(), time.monotonic() - t0
    except Exception as e:  # noqa: BLE001 — latencies of failures count too
        return -1, str(e).encode(), time.monotonic() - t0


def _make_config(path: Path, fake_port: int) -> None:
    providers = {
        f"p{i:02d}": {
            "base_url": f"http://127.0.0.1:{fake_port}/p{i:02d}/v1",
            "api_key": "fake-key-for-test-only",
            "model_filter": None,
        }
        for i in range(N_PROVIDERS)
    }
    cfg = {
        "providers": providers,
        "believed_free": [],
        "model_reasoning": {},
        "free_limits": {},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 0,
                   "log_level": "ERROR", "request_timeout": 30,
                   "stream_timeout": 60, "workers": 1,
                   "worker_class": "gevent", "threads": 64,
                   "store_responses": False, "store_responses_for": [],
                   "log_dir": None},
    }
    path.write_text(json.dumps(cfg))


def test_warmup_builds_do_not_starve_health(tmp_path):
    """Four cold-cache lists must not push any health sample over budget."""
    import os

    fake = _Fake(("127.0.0.1", 0), _Upstream)
    fake_port = fake.server_address[1]
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    cfg = tmp_path / "config.json"
    _make_config(cfg, fake_port)
    port = _free_port()
    env = dict(os.environ)
    env["LLMPROXY_CONFIG"] = str(cfg)
    env["LLMPROXY_STATE_DIR"] = str(tmp_path / "state")
    logf = open(tmp_path / "server.log", "w")
    srv = subprocess.Popen(
        [sys.executable, "-m", "llmproxy", "--config", str(cfg),
         "--port", str(port), "--log-level", "ERROR"],
        cwd=REPO, stdout=logf, stderr=subprocess.STDOUT, env=env)
    try:
        _wait_ready(port)
        health_lat: list[float] = []
        stop = False

        def sample_health():
            while not stop:
                _s, _b, dt = _get(port, "/health", timeout=10)
                health_lat.append(dt)
                time.sleep(0.05)

        sampler = threading.Thread(target=sample_health, daemon=True)
        sampler.start()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(
                    lambda _: _get(port, "/v1/models", timeout=600), range(4)))
        finally:
            stop = True
            sampler.join(timeout=10)
        worst = max(health_lat) if health_lat else float("inf")
        assert worst < HEALTH_BUDGET_S, (
            f"/health starved during warm-up builds: worst {worst:.2f}s "
            f"over {len(health_lat)} samples")
        assert results, "no list responses recorded"
        for status, body, _dt in results:
            assert status == 200, body[:200]
            data = json.loads(body)["data"]
            assert len(data) >= N_PROVIDERS * N_MODELS, len(data)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
        logf.close()
        fake.shutdown()


def test_warm_hit_returns_pristine_models(monkeypatch, tmp_path):
    """A warm only_if_empty hit must not hand out dicts a build already mutated.

    _build_models_list rewrites ids/names in place, and the rebuild shares its
    last-built list with warm callers. Without copies, the second serve would
    re-look-up display-form ids and append name suffixes a second time.
    """
    providers = {"pa": {"base_url": "http://pa.example/v1", "api_key": "k"}}
    cfg = {"providers": providers, "server": {"log_level": "ERROR"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("LLMPROXY_CONFIG", str(path))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)

    def fake_fetch(name, _cfg, _timeout):
        return [{
            "id": f"{name}__m{i}",
            "name": f"m{i}",
            "context_length": 128000,
            "supported_parameters": ["tools"],
            "_route": (name, f"m{i}"),
        } for i in range(3)]

    monkeypatch.setattr(server_mod, "_fetch_provider_models", fake_fetch)
    first = server_mod._rebuild_route_cache(providers, timeout=5, only_if_empty=True)
    assert len(first) == 3
    pristine = copy.deepcopy(first)
    # What _build_models_list does to every model dict, in place.
    for m in first:
        m["id"] = server_mod._display_id(m["id"])
        m["name"] = m["name"] + " (tools)"
    second = server_mod._rebuild_route_cache(providers, timeout=5, only_if_empty=True)
    assert second == pristine
