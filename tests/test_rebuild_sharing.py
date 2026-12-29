"""Rebuild sharing: one fetch flight, and never a stale borrow.

Two callers racing a cold cache must trigger a single provider fetch round:
the waiter shares the winner's result. But sharing is only safe for the same
provider settings: an admin edit of a base URL, key or filter keeps the
provider names, and serving the previous build's list would silently keep
routing on the old config.
"""

from __future__ import annotations

import importlib
import json
import threading
from pathlib import Path


def _make_server(monkeypatch, tmp_path: Path):
    providers = {
        "pa": {
            "base_url": "http://pa.example/v1",
            "api_key": "k",
            "model_filter": None,
        }
    }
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
    return server_mod


def _models(names):
    return [
        {
            "id": f"pa__{n}",
            "name": n,
            "context_length": 128000,
            "supported_parameters": ["tools"],
            "_route": ("pa", n),
        }
        for n in names
    ]


def test_config_edit_during_rebuild_wins(monkeypatch, tmp_path):
    """Same names, changed filter mid-rebuild: the waiter refetches.

    Thread 1 starts a rebuild with no filter; while its fetch is held open,
    thread 2 rebuilds with a filter keeping only m1. The waiter must not
    borrow thread 1's list: a fetch with the new settings has to run, and
    the final cache must hold m1 without m0.
    """
    server = _make_server(monkeypatch, tmp_path)
    entered = threading.Event()
    release = threading.Event()
    calls: list = []

    def fake_fetch(name, cfg, _timeout):
        entered.set()
        assert release.wait(timeout=30), "fetch held open past the test"
        calls.append(cfg.get("model_filter"))
        filt = cfg.get("model_filter")
        keep = ["m0", "m1"] if filt is None else [m for m in ("m0", "m1") if m in filt]
        return _models(keep)

    monkeypatch.setattr(server, "_fetch_provider_models", fake_fetch)
    cfg_a = {"pa": {"base_url": "http://pa.example/v1", "api_key": "k",
                    "model_filter": None}}
    cfg_b = {"pa": {"base_url": "http://pa.example/v1", "api_key": "k",
                    "model_filter": ["m1"]}}
    out: dict = {}

    def run(key, cfg):
        out[key] = server._rebuild_route_cache(cfg, timeout=5)

    t1 = threading.Thread(target=run, args=("a", cfg_a), daemon=True)
    t1.start()
    assert entered.wait(timeout=30), "first fetch never started"
    t2 = threading.Thread(target=run, args=("b", cfg_b), daemon=True)
    t2.start()
    release.set()
    t1.join(timeout=60)
    t2.join(timeout=60)
    assert not t1.is_alive() and not t2.is_alive(), "rebuild threads hung"

    assert ["m1"] in calls, f"no fetch ran with the new filter: {calls}"
    cache = server._model_route_cache
    assert "pa__m1" in cache, "new-filter model missing from final cache"
    assert "pa__m0" not in cache and "pa/m0" not in cache, (
        "old-config model leaked into the final cache")


def test_failed_rebuild_releases_lock(monkeypatch, tmp_path):
    """An all-failing fetch round returns empty but must not wedge the lock."""
    server = _make_server(monkeypatch, tmp_path)
    state = {"fail": True}

    def fake_fetch(name, _cfg, _timeout):
        if state["fail"]:
            raise ConnectionError("upstream down")
        return _models(["m0"])

    monkeypatch.setattr(server, "_fetch_provider_models", fake_fetch)
    cfg = {"pa": {"base_url": "http://pa.example/v1", "api_key": "k",
                  "model_filter": None}}
    assert server._rebuild_route_cache(cfg, timeout=5) == []
    state["fail"] = False
    assert len(server._rebuild_route_cache(cfg, timeout=5)) == 1
