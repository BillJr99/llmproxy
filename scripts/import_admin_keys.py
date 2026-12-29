#!/usr/bin/env python3
"""import_admin_keys.py — copy named variables from an env file into config.json.

A PERSON runs this, once, to put the usage keys into config.json without pasting
them into a chat or a shell history. The variable NAMES come from
``llmproxy/admin_keys.py``; the values come from a ``KEY=VALUE`` file that is
read and never printed.

The rule, and the tests pin it: nothing about a value appears in the output, the
errors or a traceback. Not the value, its length, its prefix or a hash of it.
Only the variable name and one of: added / already set / not found /
provider not in config / wrong host.

    python scripts/import_admin_keys.py --from .env --config config.json
    python scripts/import_admin_keys.py --from .env --config config.json --dry-run
    python scripts/import_admin_keys.py --from .env --config config.json --only openai,anthropic
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import stat
import sys
import tempfile

# The default map: provider -> variable, from the one table.
DEFAULT_MAP = {row["provider"]: row["variable"] for row in
               __import__("llmproxy.admin_keys", fromlist=["entries"]).entries()}


def read_envfile(path: pathlib.Path) -> dict:
    """Parse a plain KEY=VALUE env file. Nothing is executed or sourced."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            out[key] = value
    return out


def _provider_host(config: dict, provider: str) -> str:
    cfg = (config.get("providers") or {}).get(provider) or {}
    url = str(cfg.get("base_url") or "")
    try:
        from urllib.parse import urlsplit
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _reader_host(provider: str) -> str | None:
    """The host the provider's usage reader is pinned to, if it has one."""
    try:
        from llmproxy import usage_readers
        reader = usage_readers._READERS.get(provider)
        return reader.host if reader else None
    except Exception:  # noqa: BLE001 -- a missing reader is not a failure here
        return None


def plan(config: dict, env: dict, mapping: dict, only=(), replace: bool = False) -> list[dict]:
    """What the run would do. No value is ever read into the result."""
    rows = []
    providers = (config.get("providers") or {})
    for provider, variable in mapping.items():
        if only and provider not in only:
            continue
        if provider not in providers:
            rows.append({"provider": provider, "variable": variable, "status": "provider not in config"})
            continue
        host = _reader_host(provider)
        if host and _provider_host(config, provider) not in ("", host):
            rows.append({"provider": provider, "variable": variable, "status": "wrong host"})
            continue
        if variable not in env:
            rows.append({"provider": provider, "variable": variable, "status": "not found"})
            continue
        existing = (providers.get(provider) or {}).get("admin_api_key")
        if existing and not replace:
            rows.append({"provider": provider, "variable": variable, "status": "already set"})
            continue
        rows.append({"provider": provider, "variable": variable, "status": "added"})
    return rows


def apply_rows(config: dict, env: dict, rows: list[dict]) -> None:
    """Write the decided rows into *config*, in place."""
    providers = config.setdefault("providers", {})
    for row in rows:
        if row["status"] != "added":
            continue
        cfg = providers.setdefault(row["provider"], {})
        cfg["admin_api_key"] = env[row["variable"]]


def _check_file(path: pathlib.Path) -> os.stat_result:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != os.geteuid() or info.st_mode & 0o022):
        raise PermissionError("unsafe configuration file")
    return info


def _atomic_write(path: pathlib.Path, data: bytes, mode: int = 0o600) -> None:
    """Stage privately on the same filesystem and clean up on failed writes."""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = pathlib.Path(directory) / "new"
        with tmp.open("xb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="envfile", required=True, type=pathlib.Path,
                    help="the env file to read (KEY=VALUE; never printed)")
    ap.add_argument("--config", required=True, type=pathlib.Path,
                    help="the config.json to change")
    ap.add_argument("--map", action="append", default=[], metavar="VAR=provider",
                    help="override the default provider->variable map")
    ap.add_argument("--only", default="", help="comma-separated providers to touch")
    ap.add_argument("--replace", action="store_true",
                    help="replace a key that is already set")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    mapping = dict(DEFAULT_MAP)
    for item in args.map:
        if "=" not in item:
            print(f"bad --map {item!r} (want VAR=provider)", file=sys.stderr)
            return 2
        var, _, provider = item.partition("=")
        mapping[provider.strip()] = var.strip()
    only = {p.strip() for p in args.only.split(",") if p.strip()}

    try:
        env = read_envfile(args.envfile)
    except OSError as exc:
        print(f"could not read {args.envfile}: {type(exc).__name__}", file=sys.stderr)
        return 2

    try:
        folder = args.config.parent.lstat()
        if (not stat.S_ISDIR(folder.st_mode) or folder.st_uid != os.geteuid()
                or folder.st_mode & 0o022):
            raise PermissionError("unsafe configuration directory")
        info = _check_file(args.config)
        before = args.config.read_bytes()
        config = json.loads(before.decode("utf-8"))
    except (OSError, ValueError) as exc:
        print(f"could not read {args.config}: {type(exc).__name__}", file=sys.stderr)
        return 2
    if not isinstance(config, dict):
        print("config.json is not a JSON object", file=sys.stderr)
        return 2

    rows = plan(config, env, mapping, only, args.replace)
    for row in rows:
        print(f"  {row['status']:<22} {row['provider']}  ({row['variable']})")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    if not any(row["status"] == "added" for row in rows):
        print("nothing to change")
        return 0
    apply_rows(config, env, rows)
    after = (json.dumps(config, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    if after == before:
        print("nothing to change")
        return 0

    backup = args.config.with_name(args.config.name + ".bak")
    try:
        if backup.exists() or backup.is_symlink():
            _check_file(backup)
        current = _check_file(args.config)
        if (not os.path.samestat(current, info) or current.st_mode != info.st_mode
                or args.config.read_bytes() != before):
            raise OSError("configuration changed")
        _atomic_write(backup, before)
        _atomic_write(args.config, after, info.st_mode & 0o600)
    except OSError as exc:
        print(f"write failed ({type(exc).__name__})", file=sys.stderr)
        return 3
    print(f"wrote {args.config}; the previous file is {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
