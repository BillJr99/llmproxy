"""Step 2 live contract: the reply echoes what the store really did.

Full-stack through Flask's test client against a fake upstream on localhost.
A refused previous_response_id keeps the exact 400 shape omp falls back on.
"""

from __future__ import annotations

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

OUTPUT_TEXT = "r" * 700


class FakeUpstream(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        self.rfile.read(length)
        body = json.dumps({
            "id": "chatcmpl-fake", "object": "chat.completion", "created": 1,
            "model": "free-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": OUTPUT_TEXT},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def fake_port():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def make_client(monkeypatch, tmp_path, fake_port, server_extra):
    cfg = {
        "providers": {"fakeprov": {
            "base_url": f"http://127.0.0.1:{fake_port}/v1",
            "api_key": "fake-key-for-test-only",
            "model_filter": None}},
        "believed_free": ["fakeprov/free-model"],
        "model_reasoning": {"fakeprov/free-model": "standard"},
        "free_limits": {},
        "sync_believed_free_on_startup": False,
        "server": {
            "host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
            "request_timeout": 30, "stream_timeout": 30,
            **server_extra,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("LLMPROXY_CONFIG", str(path))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    config_mod.load_config(force_reload=True)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    server_mod.app.config["TESTING"] = True
    return server_mod.app.test_client()


def post(client, text, store=None, previous=None, agent="test-client/1"):
    body = {"model": "fakeprov/free-model", "input": text}
    if store is not None:
        body["store"] = store
    if previous is not None:
        body["previous_response_id"] = previous
    return client.post("/v1/responses", json=body,
                       headers={"User-Agent": agent})


def test_off_by_default_keeps_nothing_even_when_asked(monkeypatch, tmp_path, fake_port):
    client = make_client(monkeypatch, tmp_path, fake_port, {})
    rid = post(client, "hello " + "t" * 700, store=True).get_json()["id"]
    assert post(client, "x", store=True).get_json()["store"] is False
    assert client.get(f"/v1/responses/{rid}").status_code == 404


def test_refused_previous_response_id_keeps_its_clear_400(monkeypatch, tmp_path, fake_port):
    """The exact shape omp falls back on: 400, invalid_request_error, id named."""
    client = make_client(monkeypatch, tmp_path, fake_port, {})
    r = post(client, "follow", previous="resp_missing_123")
    assert r.status_code == 400
    err = r.get_json()["error"]
    assert err["type"] == "invalid_request_error"
    assert "resp_missing_123" in err["message"]
    assert "server.store_responses" in err["message"]


def test_store_on_keeps_and_follows_up(monkeypatch, tmp_path, fake_port):
    client = make_client(monkeypatch, tmp_path, fake_port, {"store_responses": True})
    first = post(client, "first " + "t" * 700)
    assert first.get_json()["store"] is True
    assert client.get(f"/v1/responses/{first.get_json()['id']}").status_code == 200
    again = post(client, "second", previous=first.get_json()["id"])
    assert again.status_code == 200


def test_explicit_opt_out_is_honored_when_on(monkeypatch, tmp_path, fake_port):
    client = make_client(monkeypatch, tmp_path, fake_port, {"store_responses": True})
    rid = post(client, "hello " + "t" * 700, store=False).get_json()["id"]
    body = post(client, "y", store=False).get_json()
    assert body["store"] is False
    assert client.get(f"/v1/responses/{rid}").status_code == 404


def test_client_list_keeps_only_named_agents(monkeypatch, tmp_path, fake_port):
    client = make_client(monkeypatch, tmp_path, fake_port,
                         {"store_responses_for": ["opencode"]})
    kept = post(client, "hello " + "t" * 700, agent="opencode/1.0").get_json()
    assert kept["store"] is True
    assert client.get(f"/v1/responses/{kept['id']}").status_code == 200
    dropped = post(client, "hello " + "t" * 700, agent="other/2.0").get_json()
    assert dropped["store"] is False


def test_oversize_transcript_is_not_kept_but_answers(monkeypatch, tmp_path, fake_port):
    import os as _os

    noise = _os.urandom(3 * 1024 * 1024 // 2 + 1).hex()[:3 * 1024 * 1024]
    client = make_client(monkeypatch, tmp_path, fake_port,
                         {"store_responses": True, "store_responses_max_mb": 1})
    body = post(client, "w" + noise).get_json()
    assert body["store"] is False
    assert client.get(f"/v1/responses/{body['id']}").status_code == 404
