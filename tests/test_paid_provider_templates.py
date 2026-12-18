"""Atlara, Lunomi and Cheaper Inference: paid templates that never join a free pool.

Cheaper Inference is also opt-in. Every way of adding it must leave it with no
enabled model and out of every virtual model.
"""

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


def test_cheaper_inference_is_the_only_template_hidden_from_virtual_models():
    hidden = [t["key"] for t in providers.get_provider_templates()
              if t.get("expose_to_virtual_models") is False]
    assert hidden == [KEY]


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
