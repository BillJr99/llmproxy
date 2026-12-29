"""The usage-key table and the import script.

The contract Bill set: the variable NAMES come from the table, the values come
from an env file a person keeps, and nothing about a value -- not the value, its
length, its prefix, a hash of it -- appears in the output, the errors or a
traceback.
"""

from __future__ import annotations

import json
from pathlib import Path

from llmproxy import admin_keys
from scripts import import_admin_keys as imp


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    p.chmod(0o600)
    return p


def test_every_table_row_names_a_variable_and_a_page():
    rows = admin_keys.entries()
    assert rows, "the table must not be empty"
    for row in rows:
        assert row["variable"].isupper() and "_" in row["variable"], row
        assert row["page"].startswith("https://"), row
        assert row["permission"], row


def test_the_table_covers_the_providers_the_monitor_reads_with_extra_keys():
    names = {row["provider"] for row in admin_keys.entries()}
    assert {"openai", "anthropic", "aihubmix", "openrouter", "openmathmodel",
            "fireworks", "requesty", "xai"} <= names, names


def test_a_provider_with_no_extra_key_is_not_asked():
    assert admin_keys.needs_extra_key("deepseek") is False
    assert admin_keys.env_reference("deepseek") is None
    assert admin_keys.env_reference("openai") == "${OPENAI_ADMIN_KEY}"


def test_the_env_file_parser_handles_quotes_and_comments(tmp_path):
    envfile = _write(tmp_path, "e.env", """
# a comment
export OPENAI_ADMIN_KEY=abc123
ANTHROPIC_ADMIN_KEY="quoted value"
FIREWORKS_ACCOUNT_ID='single'
EMPTY=
""")
    env = imp.read_envfile(envfile)
    assert env["OPENAI_ADMIN_KEY"] == "abc123"
    assert env["ANTHROPIC_ADMIN_KEY"] == "quoted value"
    assert env["FIREWORKS_ACCOUNT_ID"] == "single"
    assert env["EMPTY"] == ""


def _config(tmp_path: Path) -> Path:
    cfg = {"providers": {
        "openai": {"base_url": "https://api.openai.com/v1", "api_key": "k"},
        "deepseek": {"base_url": "https://api.deepseek.com/v1", "api_key": "k"},
    }}
    return _write(tmp_path, "config.json", json.dumps(cfg))


def test_the_dry_run_names_the_status_and_never_the_value(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env", "OPENAI_ADMIN_KEY=supersecretvalue\n")
    cfg = _config(tmp_path)
    rc = imp.main(["--from", str(envfile), "--config", str(cfg), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "added" in out and "openai" in out and "OPENAI_ADMIN_KEY" in out
    assert "supersecretvalue" not in out


def test_applying_writes_the_key_and_leaves_a_backup(tmp_path):
    envfile = _write(tmp_path, "e.env", "OPENAI_ADMIN_KEY=supersecretvalue\n")
    cfg = _config(tmp_path)
    before = cfg.read_text()
    assert imp.main(["--from", str(envfile), "--config", str(cfg)]) == 0
    after = json.loads(cfg.read_text())
    assert after["providers"]["openai"]["admin_api_key"] == "supersecretvalue"
    # The untouched provider is untouched, and the file keeps its shape.
    assert "admin_api_key" not in after["providers"]["deepseek"]
    assert (tmp_path / "config.json.bak").exists()
    assert (tmp_path / "config.json.bak").stat().st_mode & 0o777 == 0o600
    # The backup holds the file as it was, byte for byte.
    assert (tmp_path / "config.json.bak").read_text() == before


def test_a_provider_not_in_config_is_named_not_skipped_silently(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env", "OPENROUTER_MANAGEMENT_KEY=secret\n")
    cfg = _config(tmp_path)
    imp.main(["--from", str(envfile), "--config", str(cfg), "--dry-run"])
    out = capsys.readouterr().out
    assert "provider not in config" in out and "openrouter" in out
    assert "secret" not in out


def test_an_existing_key_is_kept_without_replace(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env", "OPENAI_ADMIN_KEY=newvalue\n")
    cfg = _write(tmp_path, "config.json", json.dumps(
        {"providers": {"openai": {"base_url": "https://api.openai.com/v1",
                                  "api_key": "k", "admin_api_key": "oldvalue"}}}))
    imp.main(["--from", str(envfile), "--config", str(cfg), "--dry-run"])
    assert "already set" in capsys.readouterr().out
    assert json.loads(cfg.read_text())["providers"]["openai"]["admin_api_key"] == "oldvalue"


def test_replace_writes_the_new_key(tmp_path):
    envfile = _write(tmp_path, "e.env", "OPENAI_ADMIN_KEY=newvalue\n")
    cfg = _write(tmp_path, "config.json", json.dumps(
        {"providers": {"openai": {"base_url": "https://api.openai.com/v1",
                                  "api_key": "k", "admin_api_key": "oldvalue"}}}))
    assert imp.main(["--from", str(envfile), "--config", str(cfg), "--replace"]) == 0
    assert json.loads(cfg.read_text())["providers"]["openai"]["admin_api_key"] == "newvalue"


def test_broken_json_leaves_the_file_untouched(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env", "OPENAI_ADMIN_KEY=secret\n")
    cfg = _write(tmp_path, "config.json", "{not json")
    rc = imp.main(["--from", str(envfile), "--config", str(cfg)])
    assert rc == 2
    assert cfg.read_text() == "{not json"


def test_no_value_appears_in_an_error(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env", "OPENAI_ADMIN_KEY=supersecretvalue\n")
    cfg = _write(tmp_path, "config.json", "{not json")
    imp.main(["--from", str(envfile), "--config", str(cfg)])
    captured = capsys.readouterr()
    assert "supersecretvalue" not in captured.out + captured.err


def test_the_map_can_be_overridden(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env", "MY_OPENAI_KEY=secret\n")
    cfg = _config(tmp_path)
    imp.main(["--from", str(envfile), "--config", str(cfg), "--dry-run",
              "--map", "MY_OPENAI_KEY=openai"])
    out = capsys.readouterr().out
    assert "MY_OPENAI_KEY" in out and "added" in out
    assert "secret" not in out


def test_only_limits_the_run(tmp_path, capsys):
    envfile = _write(tmp_path, "e.env",
                     "OPENAI_ADMIN_KEY=secret1\nANTHROPIC_ADMIN_KEY=secret2\n")
    cfg = _write(tmp_path, "config.json", json.dumps({"providers": {
        "openai": {"base_url": "https://api.openai.com/v1", "api_key": "k"},
        "anthropic": {"base_url": "https://api.anthropic.com/v1", "api_key": "k"}}}))
    imp.main(["--from", str(envfile), "--config", str(cfg), "--dry-run", "--only", "openai"])
    out = capsys.readouterr().out
    assert "openai" in out and "anthropic" not in out


def _synthetic_import(cfg, monkeypatch):
    monkeypatch.setattr(imp, "read_envfile", lambda _: {"OPENAI_ADMIN_KEY": "test-only"})
    return imp.main(["--from", "unused", "--config", str(cfg)])


def test_failed_replace_preserves_config_and_removes_temporary_data(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    backup = _write(tmp_path, "config.json.bak", "older backup")
    original = cfg.read_bytes()
    replace = imp.os.replace

    def fail_config(source, target):
        if target == cfg:
            raise OSError("simulated failure")
        return replace(source, target)

    monkeypatch.setattr(imp.os, "replace", fail_config)
    assert _synthetic_import(cfg, monkeypatch) == 3
    assert cfg.read_bytes() == backup.read_bytes() == original
    assert backup.stat().st_mode & 0o777 == 0o600
    assert set(tmp_path.iterdir()) == {cfg, backup}


def test_failed_backup_preserves_both_files(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    original = cfg.read_bytes()
    backup = _write(tmp_path, "config.json.bak", "older backup")

    def fail_backup(source, target):
        assert target == backup
        raise OSError("simulated failure")

    monkeypatch.setattr(imp.os, "replace", fail_backup)
    assert _synthetic_import(cfg, monkeypatch) == 3
    assert cfg.read_bytes() == original
    assert backup.read_text() == "older backup"
    assert set(tmp_path.iterdir()) == {cfg, backup}


def test_refuses_shared_or_linked_config_directory(tmp_path, monkeypatch):
    folder = tmp_path / "private"
    folder.mkdir(mode=0o700)
    cfg = _config(folder)
    original = cfg.read_bytes()
    link = tmp_path / "link"
    link.symlink_to(folder, target_is_directory=True)
    assert _synthetic_import(link / cfg.name, monkeypatch) != 0
    folder.chmod(0o770)
    assert _synthetic_import(cfg, monkeypatch) != 0
    assert cfg.read_bytes() == original
    assert list(folder.iterdir()) == [cfg]


def test_refuses_linked_backup_before_writing(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    original = cfg.read_bytes()
    other = _write(tmp_path, "other", "unchanged")
    cfg.with_suffix(".json.bak").symlink_to(other)
    assert _synthetic_import(cfg, monkeypatch) != 0
    assert other.read_text() == "unchanged"
    assert cfg.read_bytes() == original


def test_refuses_linked_and_group_writable_config(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    original = cfg.read_bytes()
    link = tmp_path / "link"
    link.symlink_to(cfg)
    assert _synthetic_import(link, monkeypatch) != 0
    cfg.chmod(0o660)
    assert _synthetic_import(cfg, monkeypatch) != 0
    assert cfg.read_bytes() == original
