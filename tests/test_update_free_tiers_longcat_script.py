"""Exercise the interactive migration with synthetic application configs."""

import errno
import fcntl
import json
import os
import pty
import select
import stat
import subprocess
import termios
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "update-free-tiers-longcat.sh"
PLACEHOLDER = b"fixture-placeholder-not-a-key"


def run_migration(llm_path, pioc_path, samba_answer, *, paths_as_env=False):
    command = ["bash", str(SCRIPT)]
    env = dict(os.environ)
    if paths_as_env:
        env.update(LLMPROXY_CONFIG=str(llm_path), PICOMPAT_CONFIG=str(pioc_path))
    else:
        command.extend(["--llmproxy-config", str(llm_path), "--pioc-config", str(pioc_path)])

    master, slave = pty.openpty()

    def attach_terminal():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(
        command,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        preexec_fn=attach_terminal,
        env=env,
    )
    os.close(slave)
    output = bytearray()
    prompts = [
        (b"payment method linked? [y/N]", samba_answer + b"\n"),
        (b"LongCat API key (hidden):", PLACEHOLDER + b"\n"),
    ]
    try:
        deadline = time.monotonic() + 10
        while True:
            ready, _, _ = select.select([master], [], [], max(0, deadline - time.monotonic()))
            assert ready, "interactive migration timed out"
            try:
                chunk = os.read(master, 4096)
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise
                break
            if not chunk:
                break
            output.extend(chunk)
            if prompts and prompts[0][0] in output:
                _, response = prompts.pop(0)
                # The prompt is printed just before read -s switches off echo.
                if not prompts:
                    while termios.tcgetattr(master)[3] & termios.ECHO:
                        assert time.monotonic() < deadline, "hidden input did not start"
                        time.sleep(0.01)
                os.write(master, response)
        return proc.wait(timeout=1), bytes(output)
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path.read_bytes()


def test_migration_updates_both_and_reruns_without_duplicate_or_key_echo(tmp_path):
    llm_path = tmp_path / "llmproxy fixture.json"
    pioc_path = tmp_path / "pi extension.json"
    llm_original = write_json(
        llm_path,
        {
            "providers": {
                "unrelated": {"base_url": "https://example.invalid/v1"},
                "sambanova": {"api_key": "fixture-placeholder"},
                "pollinations": {
                    "base_url": "https://text.pollinations.ai/openai",
                    "free_tier_enabled": False,
                },
            },
            "believed_free": ["unrelated/model", "llm7/not-free", "sambanova/old-free"],
            "free_limits": {"mistral/old-free": {"requests_per_day": 20}, "unrelated/model": {}},
        },
    )
    pioc_original = write_json(pioc_path, {"previousModel": "saved", "providers": {}})

    result, output = run_migration(llm_path, pioc_path, b"n")
    assert result == 0, output
    assert PLACEHOLDER not in output
    llm = json.loads(llm_path.read_text())
    pioc = json.loads(pioc_path.read_text())
    assert llm["providers"]["longcat"] == {
        "base_url": "https://api.longcat.chat/openai/v1",
        "api_key": PLACEHOLDER.decode(),
        "model_filter": None,
    }
    assert llm["providers"]["sambanova"]["free_tier_enabled"] is True
    assert llm["providers"]["pollinations"]["free_tier_enabled"] is False
    assert llm["providers"]["pollinations"]["base_url"] == "https://text.pollinations.ai/openai"
    assert "model_filter" not in llm["providers"]["pollinations"]
    assert llm["providers"]["unrelated"] == {"base_url": "https://example.invalid/v1"}
    assert llm["believed_free"] == ["unrelated/model"]
    assert llm["free_limits"] == {"unrelated/model": {}}
    assert pioc["previousModel"] == "saved"
    assert pioc["providers"]["longcat"] == {
        "displayName": "LongCat API Platform",
        "baseUrl": "https://api.longcat.chat/openai/v1",
        "apiKey": PLACEHOLDER.decode(),
        "cachedModels": [],
    }
    llm_backup, = tmp_path.glob(llm_path.name + ".backup-*")
    pioc_backup, = tmp_path.glob(pioc_path.name + ".backup-*")
    assert llm_backup.read_bytes() == llm_original
    assert pioc_backup.read_bytes() == pioc_original
    assert stat.S_IMODE(llm_backup.stat().st_mode) == 0o600
    assert stat.S_IMODE(pioc_backup.stat().st_mode) == 0o600

    result, output = run_migration(llm_path, pioc_path, b"n", paths_as_env=True)
    assert result == 0, output
    assert PLACEHOLDER not in output
    assert len(list(tmp_path.glob("*.backup-*"))) == 2

    result, output = run_migration(llm_path, pioc_path, b"yes")
    assert result == 0, output
    assert PLACEHOLDER not in output
    llm = json.loads(llm_path.read_text())
    assert llm["providers"]["sambanova"]["free_tier_enabled"] is False
    assert len(list(tmp_path.glob(llm_path.name + ".backup-*"))) == 2
    assert len(list(tmp_path.glob(pioc_path.name + ".backup-*"))) == 1


def test_invalid_second_config_leaves_both_unchanged(tmp_path):
    llm_path = tmp_path / "synthetic llm.json"
    pioc_path = tmp_path / "synthetic pi.json"
    original = write_json(llm_path, {"providers": {"sambanova": {}}})
    invalid = b'{"providers": {"longcat": false}}'
    pioc_path.write_bytes(invalid)

    result, output = run_migration(llm_path, pioc_path, b"n")

    assert result != 0
    assert b"Expected a longcat provider object" in output
    assert PLACEHOLDER not in output
    assert llm_path.read_bytes() == original
    assert pioc_path.read_bytes() == invalid
    assert not list(tmp_path.glob("*.backup-*"))


def test_different_longcat_host_is_not_replaced(tmp_path):
    llm_path = tmp_path / "llm.json"
    pioc_path = tmp_path / "pi.json"
    llm_original = write_json(
        llm_path, {"providers": {"longcat": {"base_url": "https://custom.invalid/v1"}}}
    )
    pioc_original = write_json(pioc_path, {"providers": {}})

    result, output = run_migration(llm_path, pioc_path, b"n")

    assert result != 0
    assert b"uses a different endpoint" in output
    assert PLACEHOLDER not in output
    assert llm_path.read_bytes() == llm_original
    assert pioc_path.read_bytes() == pioc_original
    assert not list(tmp_path.glob("*.backup-*"))


def test_migration_keeps_an_explicit_longcat_filter(tmp_path):
    llm_path = tmp_path / "proxy.json"
    pioc_path = tmp_path / "pi.json"
    write_json(llm_path, {"providers": {"longcat": {"model_filter": []}}})
    write_json(pioc_path, {"providers": {}})
    result, output = run_migration(llm_path, pioc_path, b"n")
    assert result == 0, output
    assert json.loads(llm_path.read_text())["providers"]["longcat"]["model_filter"] == []
