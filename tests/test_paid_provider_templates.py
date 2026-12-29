"""Paid templates never join a free pool. Opt-in templates also exclude virtual models."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from llmproxy import providers, server

REPO = Path(__file__).resolve().parent.parent
KEY = "cheaper-inference"
BASE_URLS = {
    "atlara": "https://api.atlara.ai/v1",
    "bambooed": "https://bambooed.ai/v1",
    "hopscotch": "https://api.hopscotchlabs.ai/v1",
    "droprouter": "https://droprouter.com/v1",
    "trustedrouter": "https://api.trustedrouter.com/v1",
    "martllm": "https://api.martllm.com/v1",
    "lunomi": "https://api.lunomi.io/v1",
    KEY: "https://api.cheaperinference.com/v1",
}


def _template(key):
    return next(t for t in providers.get_provider_templates() if t["key"] == key)


def _assert_opt_in(entry):
    assert entry["model_filter"] == []
    assert entry["expose_to_virtual_models"] is False
    assert entry["models_url"].startswith(BASE_URLS[KEY])


@pytest.mark.parametrize("key,base_url", BASE_URLS.items())
def test_entry_is_paid(key, base_url):
    entry = providers.load_data()["providers"][key]
    assert entry["base_url"] == base_url
    assert entry["key_required"] is True
    assert entry["believed_free"] == []
    assert entry["free_limits"] == {}


def test_cheaper_inference_is_never_free_even_when_the_id_says_so():
    config = {"providers": {KEY: {"base_url": BASE_URLS[KEY]}}}
    for model in ("nemotron-3.5-lightning-free", "s3-pro-free", "gpt-5.4-mini"):
        assert not server._is_model_free(KEY, model, config)


def test_only_the_opt_in_templates_are_hidden_from_virtual_models():
    hidden = [t["key"] for t in providers.get_provider_templates()
              if t.get("expose_to_virtual_models") is False]
    assert hidden == [KEY, "bambooed", "hopscotch", "droprouter", "trustedrouter", "martllm"]


@pytest.mark.parametrize("matches", [True, False])
def test_hopscotch_only_registers_selected_chat_models(monkeypatch, matches):
    allowed = ["z-ai/glm-5.3", "anthropic/claude-sonnet-5-5", "moonshot-kimi/kimi-k3.1-pro"]
    entry = json.loads((REPO / "config.example.json").read_text(encoding="utf-8"))["providers"]["hopscotch"]
    assert entry["model_filter"] == _template("hopscotch")["example_model_filter"] == allowed
    assert not server._provider_exposes_to_virtual_models(entry)
    entry["api_key"] = "test-key"
    expected = allowed if matches else []
    catalog = ["other/image", "other/embedding", "z-ai/glm-5.3-fast", *expected]

    def discover(url, headers, timeout):
        assert url == "https://api.hopscotchlabs.ai/v1/models"
        assert headers["Authorization"] == "Bearer test-key"
        resp = server.requests.Response()
        resp.status_code = 200
        resp._content = json.dumps({"data": [{"id": uid} for uid in catalog]}).encode()
        return resp

    monkeypatch.setattr(server.requests, "get", discover)
    models, reachable, error = server._fetch_provider_models_with_status("hopscotch", entry, 5)
    assert reachable and error is None
    assert [m["_upstream_id"] for m in models] == expected


def test_bambooed_lists_its_models_when_cloudflare_blocks_the_catalog(monkeypatch):
    example = json.loads((REPO / "config.example.json").read_text(encoding="utf-8"))
    entry = example["providers"]["bambooed"]
    assert not server._provider_exposes_to_virtual_models(entry)
    assert not server._is_model_free("bambooed", "panda-1", {"providers": {"bambooed": entry}})

    def blocked(*_args, **_kwargs):
        resp = server.requests.Response()
        resp.status_code = 403
        return resp

    monkeypatch.setattr(server.requests, "get", blocked)
    models, reachable, error = server._fetch_provider_models_with_status("bambooed", entry, 5)
    assert len(models) == 5 and not reachable and "403" in error
    caps = providers.load_data()["providers"]["bambooed"]["model_capabilities"]
    assert caps == {"bambooed/panda-1": ["reasoning"], "bambooed/pandesign-1": ["reasoning"]}


def test_example_config_is_opt_in():
    example = json.loads((REPO / "config.example.json").read_text(encoding="utf-8"))
    _assert_opt_in(example["providers"][KEY])
    assert not server._provider_exposes_to_virtual_models(example["providers"][KEY])


@pytest.mark.parametrize("existing,exposed", [(None, False), ({"expose_to_virtual_models": True}, True)])
def test_wizard_entry_is_opt_in(monkeypatch, existing, exposed):
    from llmproxy import setup_wizard as sw
    idx = next(i for i, t in enumerate(sw.PROVIDER_TEMPLATES) if t["key"] == KEY)
    monkeypatch.setattr(sw, "_pick", lambda *a, **k: idx)
    monkeypatch.setattr(sw, "_prompt", lambda label, default=None, secret=False: default or "")
    monkeypatch.setattr(sw.getpass, "getpass", lambda *a, **k: "k")
    monkeypatch.setattr(sw, "_confirm", lambda *a, **k: True)
    monkeypatch.setattr(sw, "_prompt_local", lambda *a, **k: None)
    monkeypatch.setattr(sw, "_prompt_admin_api_key", lambda *a, **k: "")
    monkeypatch.setattr(sw, "_prompt_budget", lambda *a, **k: (None, None))
    name, entry = sw._setup_from_template({KEY: existing} if existing else {})
    assert name == KEY
    assert entry["model_filter"] == []
    # Re-running the wizard keeps a choice the user already made.
    assert entry["expose_to_virtual_models"] is exposed


def test_shell_script_entry_is_opt_in(tmp_path):
    text = (REPO / "scripts" / "add_provider.sh").read_text(encoding="utf-8")
    helper = tmp_path / "helper.py"
    helper.write_text(text.split("<<'PY_EOF'\n", 1)[1].split("\nPY_EOF\n", 1)[0] + "\n", encoding="utf-8")
    cfg = tmp_path / "config.json"
    env = {**os.environ, "ADD_PROVIDER_TEMPLATE": json.dumps(_template(KEY)), "ADD_PROVIDER_API_KEY": "k"}
    subprocess.run(["python3", "-I", str(helper), "merge", str(cfg), KEY, BASE_URLS[KEY]],
                   check=True, env=env, capture_output=True)
    _assert_opt_in(json.loads(cfg.read_text())["providers"][KEY])

MART_IDS = ["deepseek/deepseek-v4-flash", "google/gemini-3.1-flash-lite", "z-ai/glm-5.3"]


@pytest.mark.parametrize("key", ["droprouter", "trustedrouter", "martllm"])
def test_direct_catalog_policy(monkeypatch, key):
    entry = {"base_url": BASE_URLS[key], "api_key": "test-key"}
    good = {"supported_parameters": ["tools"], "available": True, "supports_tools": True,
            "trustedrouter": {"supports_chat": True}}
    if key == "droprouter":
        good = {"type": "chat", "status": "live", "capabilities": {
            "endpoints": {"/v1/chat/completions": {"tools": True}}}}
    expected = MART_IDS if key == "martllm" else ["vendor/chat"]
    rows: list[dict] = [dict(good, id=uid) for uid in expected]
    rows[0]["supported_endpoints"] = ["/v1/chat/completions"]
    blocked = [dict(good, id=expected[0], supported_endpoints=paths)
               for paths in ([], ["/v1/embeddings"])]
    assert not any(providers.direct_catalog_allows(key, row) for row in blocked)
    if key == "droprouter":
        rows.extend([dict(good, id="offline", status="offline"), dict(good, id="audio", type="audio"),
                     dict(good, id="missing", capabilities=None), dict(good, id="bad", capabilities={
                         "endpoints": {"/v1/chat/completions": {"tools": False}}})])
    elif key == "martllm":
        rows.append(dict(good, id="other/chat"))
    else:
        rows.extend([dict(good, id="trustedrouter/auto"), dict(good, id="bad", trustedrouter=None)])

    def discover(url, headers, timeout):
        assert url == BASE_URLS[key] + "/models"
        assert "Authorization" not in headers
        resp = server.requests.Response()
        resp.status_code = 200
        resp._content = json.dumps({"data": rows}).encode()
        return resp

    monkeypatch.setattr(server.requests, "get", discover)
    monkeypatch.setattr(server, "_model_route_cache", {})
    cfg = {"providers": {key: entry}}
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    assert not server._provider_exposes_to_virtual_models(entry)
    assert not server._is_model_free(key, "model:free", cfg)
    assert [m["_upstream_id"] for m in server._fetch_provider_models(key, entry, 5)] == expected
    direct = f"{key}/{expected[0]}"
    with server.app.test_request_context():
        assert server._resolve_provider(direct)[:3] == (key, entry, expected[0])
        assert not server._resolve_panel_list([direct], cfg)
        rows[:] = [dict(good, id=expected[0], supported_parameters="tools"),
                   dict(good, id=expected[0], trustedrouter={"supports_chat": 1}, available=False),
                   dict(good, id=expected[0], trustedrouter={}, supports_tools=False)]
        if key == "droprouter":
            rows[:] = [dict(good, id=expected[0], capabilities={"endpoints": {"/v1/chat/completions": {"tools": 1}}})]
        assert not server._fetch_provider_models(key, entry, 5)
        error = server._resolve_provider(direct)[-1]
        assert error is not None and error.status_code == 403
        rows[:] = [dict(good, id=expected[0])]
        entry["api_key"] = ""
        error = server._resolve_provider(direct)[-1]
        assert error is not None and error.status_code == 403


@pytest.mark.parametrize("key", ["droprouter", "trustedrouter", "martllm"])
def test_direct_templates_fail_closed(monkeypatch, key):
    entry = json.loads((REPO / "config.example.json").read_text())["providers"][key]
    assert entry["expose_to_virtual_models"] is _template(key)["expose_to_virtual_models"] is False
    assert entry["model_filter"] == _template(key).get("example_model_filter") == (
        MART_IDS if key == "martllm" else None
    )
    entry.update(api_key="test-key", model_filter=MART_IDS)

    def unavailable(*args, **kwargs):
        raise server.requests.ConnectionError("offline")

    monkeypatch.setattr(server.requests, "get", unavailable)
    models, reachable, error = server._fetch_provider_models_with_status(key, entry, 5)
    assert not models and not reachable and error

@pytest.mark.parametrize("key", ["droprouter", "trustedrouter", "martllm"])
def test_direct_inference_omits_attribution(monkeypatch, key):
    monkeypatch.setattr(server, "load_config", lambda: {})
    entry = {"base_url": BASE_URLS[key], "api_key": "test-key"}
    with server.app.test_request_context(headers={"HTTP-Referer": "client", "X-Title": "title"}):
        url, headers, _ = server._build_upstream_request(
            server.get_outbound(None), "chat/completions", BASE_URLS[key], entry, {},
            stream=False, forwarded_headers=server._forwarded_client_headers(),
        )
    assert url == BASE_URLS[key] + "/chat/completions"
    assert headers["Authorization"] == "Bearer test-key"
    assert not {"HTTP-Referer", "X-Title"}.intersection(headers)
