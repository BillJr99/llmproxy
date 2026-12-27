"""Brief-3.1 (llmproxy-memory-1227): GET /v1/models compresses and caches.

Bill: "enable requesting a compressed model list as an option so that we can
cache". gzip only when the client sends Accept-Encoding: gzip — everyone
else gets the same bytes as today. ETag over the content plus
Cache-Control: private, max-age=300, so a client can cache; If-None-Match
gives 304 with no body. Vary: Accept-Encoding. The list is built and
compressed once for each change of the list, not for each request, and the
cache holds no client-specific or key data. Streams are never compressed
(this route is not a stream).
"""

from __future__ import annotations

import gzip
import importlib

import pytest


@pytest.fixture
def server(monkeypatch, minimal_config):
    monkeypatch.setenv("LLMPROXY_CONFIG", str(minimal_config))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    return server_mod


@pytest.fixture
def client(server):
    server.app.config["TESTING"] = True
    return server.app.test_client()


def _stub_models(server, monkeypatch, model_ids):
    class _R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"id": mid, "object": "model"} for mid in model_ids]}

    monkeypatch.setattr(server.requests, "get", lambda *a, **kw: _R())


def _fresh_list(server, monkeypatch, model_ids):
    server._models_list_cache = None
    _stub_models(server, monkeypatch, model_ids)


def test_plain_client_gets_json_with_etag_and_cache_headers(client, server, monkeypatch):
    """No Accept-Encoding: same JSON bytes as today, plus ETag/cache headers."""
    _fresh_list(server, monkeypatch, ["free-model", "big-model"])
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert "gzip" not in (r.headers.get("Content-Encoding") or "")
    body = r.get_json()
    assert body["object"] == "list"
    ids = {m["id"] for m in body["data"]}
    assert any("free-model" in i for i in ids)
    assert any("big-model" in i for i in ids)
    assert r.headers.get("ETag"), "ETag required so clients can cache"
    assert r.headers.get("Cache-Control") == "private, max-age=300"
    assert "Accept-Encoding" in r.headers.get("Vary", "")


def test_gzip_client_gets_same_list_compressed(client, server, monkeypatch):
    """Accept-Encoding: gzip returns the same list, gzipped, under one ETag."""
    _fresh_list(server, monkeypatch, ["free-model", "big-model"])
    plain = client.get("/v1/models")
    assert plain.status_code == 200
    gz = client.get("/v1/models", headers={"Accept-Encoding": "gzip"})
    assert gz.status_code == 200
    assert gz.headers.get("Content-Encoding") == "gzip"
    assert gz.headers.get("ETag") == plain.headers.get("ETag")
    assert gzip.decompress(gz.data) == plain.data


def test_if_none_match_gives_304_without_body(client, server, monkeypatch):
    """A client holding the list revalidates cheaply."""
    _fresh_list(server, monkeypatch, ["free-model"])
    first = client.get("/v1/models")
    etag = first.headers.get("ETag")
    assert etag
    again = client.get("/v1/models", headers={"If-None-Match": etag})
    assert again.status_code == 304
    assert again.data == b""
    assert again.headers.get("ETag") == etag


def test_list_change_gives_new_etag(client, server, monkeypatch):
    """A changed list must not revalidate against the old ETag."""
    _fresh_list(server, monkeypatch, ["free-model"])
    etag1 = client.get("/v1/models").headers.get("ETag")
    _fresh_list(server, monkeypatch, ["free-model", "big-model"])
    r2 = client.get("/v1/models")
    assert r2.headers.get("ETag") != etag1
    stale = client.get("/v1/models", headers={"If-None-Match": etag1})
    assert stale.status_code == 200


def test_gzip_built_once_per_list_change(client, server, monkeypatch):
    """Two gzip reads of an unchanged list compress exactly once."""
    _fresh_list(server, monkeypatch, ["free-model"])
    calls = []
    real_compress = gzip.compress

    def counting(data, *a, **k):
        calls.append(1)
        return real_compress(data, *a, **k)

    monkeypatch.setattr(server.gzip, "compress", counting)
    r1 = client.get("/v1/models", headers={"Accept-Encoding": "gzip"})
    r2 = client.get("/v1/models", headers={"Accept-Encoding": "gzip"})
    assert r1.status_code == r2.status_code == 200
    assert r1.data == r2.data
    assert len(calls) == 1, f"expected one compress per list change, got {len(calls)}"
