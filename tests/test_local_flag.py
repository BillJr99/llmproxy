"""The provider-level ``"local"`` flag.

``"local": true`` tags every model of a provider as local whatever its URL;
``"local": false`` opts a loopback URL out; an absent key falls back to URL
detection (localhost, 127.x, ::1, 0.0.0.0, *.local, Docker host aliases).
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from llmproxy.config import is_local_provider, is_local_url

REPO = Path(__file__).resolve().parent.parent

SERVER = {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
          "request_timeout": 5, "stream_timeout": 5}


# ── is_local_provider ───────────────────────────────────────────────────────

@pytest.mark.parametrize("cfg, expected", [
    ({"base_url": "http://localhost:11434/v1"}, True),
    ({"base_url": "http://host.docker.internal:1234/v1"}, True),
    ({"base_url": "http://box.local:8000/v1"}, True),
    ({"base_url": "https://api.example.com/v1"}, False),
    ({"base_url": "http://192.168.1.50:11434/v1"}, False),
    ({"base_url": "http://192.168.1.50:11434/v1", "local": True}, True),
    ({"base_url": "https://gpu.example.ts.net/v1", "local": True}, True),
    ({"base_url": "http://localhost:11434/v1", "local": False}, False),
    ({"base_url": "http://localhost:11434/v1", "local": True}, True),
    ({"base_url": "https://api.example.com/v1", "local": False}, False),
    # Non-bool values are ignored, not coerced.
    ({"base_url": "https://api.example.com/v1", "local": "yes"}, False),
    ({"base_url": "http://localhost:11434/v1", "local": None}, True),
])
def test_is_local_provider(cfg, expected):
    assert is_local_provider(cfg) is expected


def test_is_local_provider_resolves_env_base_url(monkeypatch):
    monkeypatch.setenv("LLMPROXY_TEST_LOCAL_URL", "http://127.0.0.1:9000/v1")
    assert is_local_provider({"base_url": "${LLMPROXY_TEST_LOCAL_URL}"})
    assert not is_local_provider({"base_url": "${LLMPROXY_TEST_LOCAL_URL}", "local": False})


def test_url_helper_unchanged():
    assert is_local_url("http://[::1]:8080/v1")
    assert is_local_url("http://127.4.5.6/v1")
    assert not is_local_url("")
    assert not is_local_url("https://localhost.example.com/v1")


# ── routing honours the flag ────────────────────────────────────────────────

def _load_server(monkeypatch, path: Path):
    monkeypatch.setenv("LLMPROXY_CONFIG", str(path))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    return server_mod


@pytest.fixture
def server(tmp_path, monkeypatch):
    cfg = {
        "providers": {
            "lanbox": {"base_url": "http://192.168.1.50:11434/v1", "api_key": "",
                       "model_filter": None, "local": True},
            "loopcloud": {"base_url": "http://localhost:4000/v1", "api_key": "k",
                          "model_filter": None, "local": False},
            "ollama": {"base_url": "http://localhost:11434/v1", "api_key": "",
                       "model_filter": None},
            "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key": "k",
                     "model_filter": None},
        },
        "believed_free": ["lanbox/llama3", "loopcloud/free-m", "groq/free-m"],
        "model_reasoning": {},
        "free_limits": {},
        "sync_believed_free_on_startup": False,
        "server": SERVER,
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    return _load_server(monkeypatch, p)


ROUTES = {
    "lanbox/llama3": ("lanbox", "llama3"),
    "loopcloud/free-m": ("loopcloud", "free-m"),
    "ollama/qwen": ("ollama", "qwen"),
    "groq/free-m": ("groq", "free-m"),
}


def test_local_candidates_follow_flag(server):
    with patch.object(server, "_get_route_cache_snapshot", return_value=dict(ROUTES)):
        local = {c[0] for c in server._get_local_model_candidates()}
    assert local == {"lanbox", "ollama"}


def test_free_candidates_exclude_flagged_local(server):
    with patch.object(server, "_get_route_cache_snapshot", return_value=dict(ROUTES)):
        free = {c[0] for c in server._get_free_model_candidates()}
    assert "lanbox" not in free           # local: true keeps it out of /free
    assert "loopcloud" in free            # local: false lets a loopback URL in
    assert "groq" in free


def test_cost_tier_follows_flag(server):
    config = server.load_config()
    lan = config["providers"]["lanbox"]
    assert server._cost_tier("lanbox", "llama3", lan, config) == server._TIER_LOCAL
    loop = config["providers"]["loopcloud"]
    assert server._cost_tier("loopcloud", "free-m", loop, config) != server._TIER_LOCAL


# ── admin API ───────────────────────────────────────────────────────────────

@pytest.fixture
def admin(tmp_path, monkeypatch):
    cfg = {
        "providers": {"lanbox": {"base_url": "http://192.168.1.50:11434/v1",
                                 "api_key": "", "model_filter": None}},
        "believed_free": [], "model_reasoning": {}, "free_limits": {},
        "sync_believed_free_on_startup": False, "server": SERVER,
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    server_mod = _load_server(monkeypatch, p)
    server_mod.app.config["TESTING"] = True
    return server_mod.app.test_client(), p


def test_admin_put_local_roundtrip(admin):
    client, p = admin
    r = client.put("/admin/api/providers/lanbox", json={"local": True})
    assert r.status_code == 200, r.get_json()
    assert json.loads(p.read_text())["providers"]["lanbox"]["local"] is True

    view = client.get("/admin/api/providers").get_json()["lanbox"]
    assert view["local"] is True
    assert view["local_effective"] is True
    assert view["local_from_url"] is False

    r = client.put("/admin/api/providers/lanbox", json={"local": None})
    assert r.status_code == 200
    assert "local" not in json.loads(p.read_text())["providers"]["lanbox"]


def test_admin_rejects_non_bool_local(admin):
    client, _ = admin
    r = client.put("/admin/api/providers/lanbox", json={"local": "yes"})
    assert r.status_code == 400


# ── add_provider.sh merge ───────────────────────────────────────────────────

def _helper_py(tmp_path: Path) -> Path:
    """Extract the embedded python helper from scripts/add_provider.sh."""
    text = (REPO / "scripts" / "add_provider.sh").read_text()
    start = text.index("<<'PY_EOF'\n") + len("<<'PY_EOF'\n")
    end = text.index("\nPY_EOF\n", start)
    out = tmp_path / "helper.py"
    out.write_text(text[start:end] + "\n")
    return out


@pytest.mark.parametrize("url, answer, expected", [
    ("http://localhost:11434/v1", "true", None),        # matches URL default
    ("http://localhost:11434/v1", "false", False),      # opt out
    ("http://192.168.1.50:11434/v1", "true", True),     # opt in
    ("http://192.168.1.50:11434/v1", "false", None),    # matches URL default
    ("http://192.168.1.50:11434/v1", "", None),         # not asked
])
def test_add_provider_merge_local(tmp_path, url, answer, expected):
    helper = _helper_py(tmp_path)
    cfg = tmp_path / "config.json"
    env = {**os.environ, "ADD_PROVIDER_TEMPLATE": "{}", "ADD_PROVIDER_API_KEY": "",
           "ADD_PROVIDER_LOCAL": answer}
    subprocess.run(["python3", "-I", str(helper), "merge", str(cfg), "box", url],
                   check=True, env=env, capture_output=True)
    entry = json.loads(cfg.read_text())["providers"]["box"]
    assert entry.get("local") is expected
    assert ("local" in entry) is (expected is not None)


def test_add_provider_is_local_url(tmp_path):
    helper = _helper_py(tmp_path)
    def run(u):
        return subprocess.run(["python3", "-I", str(helper), "is-local-url", u],
                                       check=True, capture_output=True, text=True).stdout
    assert run("http://localhost:1/v1") == "true"
    assert run("https://api.example.com/v1") == "false"


# ── terminal wizard prompt ──────────────────────────────────────────────────

@pytest.mark.parametrize("url, existing, reply, expected", [
    ("http://localhost:11434/v1", None, "", None),             # default on, kept
    ("http://localhost:11434/v1", None, "n", False),
    ("http://192.168.1.50/v1", None, "", None),                # default off, kept
    ("http://192.168.1.50/v1", None, "y", True),
    ("http://192.168.1.50/v1", {"local": True}, "", True),     # existing flag is default
])
def test_wizard_prompt_local(monkeypatch, url, existing, reply, expected):
    from llmproxy import setup_wizard as sw
    monkeypatch.setattr("builtins.input", lambda *_: reply)
    assert sw._prompt_local(url, existing) is expected
