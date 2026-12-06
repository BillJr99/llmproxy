#!/usr/bin/env bash
# Run this migration interactively. Config contents never go to the terminal.
set +x
set +a
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash update-free-tiers-longcat.sh [--llmproxy-config PATH] [--pioc-config PATH]

Defaults: ~/.config/llmproxy/config.json and ~/.config/pi-openai-compat/config.json
Overrides: LLMPROXY_CONFIG and PICOMPAT_CONFIG, or the corresponding flags.
Use a terminal so the API key prompt can hide input. Under WSL, pass a
/mnt/<drive>/... path to update a Windows application config.

Each changed config gets a private, timestamped backup beside it. If you
need to roll back, restore both named backups to their original paths
before restarting the applications.
USAGE
}

llmproxy_path="${LLMPROXY_CONFIG:-}"
pioc_path="${PICOMPAT_CONFIG:-}"
while (( $# > 0 )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --llmproxy|--llmproxy-config|--pi-openai-compat|--pioc-config)
      if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
        printf 'Missing path for %s.\n' "$1" >&2
        exit 2
      fi
      case "$1" in
        --llmproxy|--llmproxy-config) llmproxy_path="$2" ;;
        *) pioc_path="$2" ;;
      esac
      shift 2
      ;;
    *) usage >&2; exit 2 ;;
  esac
done

if ! command -v python3 >/dev/null 2>&1; then
  printf 'Python 3 is required.\n' >&2
  exit 1
fi
if ! { exec 3<> /dev/tty; } 2>/dev/null; then
  printf 'Run this script in an interactive terminal.\n' >&2
  exit 1
fi

printf 'Does your SambaNova account have a payment method linked? [y/N] ' >&3
IFS= read -r samba_payment <&3
case "$samba_payment" in
  [Yy]|[Yy][Ee][Ss]) samba_is_free=false ;;
  ''|[Nn]|[Nn][Oo]) samba_is_free=true ;;
  *) printf 'Please answer y or n. No changes made.\n' >&2; exit 2 ;;
esac
# Unset an exported value of the same name before using the shell variable.
unset longcat_migration_key
printf 'LongCat API key (hidden): ' >&3
if ! IFS= read -r -s longcat_migration_key <&3; then
  printf '\nNo changes made.\n' >&3
  exit 1
fi
printf '\n' >&3
exec 3>&-

# The key stays in memory and passes to Python via stdin, not argv or the
# environment. Using Bash read -s also works in Git Bash MinTTY.
program=$(cat <<'PY'
import json
import os
import sys
import tempfile
from urllib.parse import urlsplit
from datetime import datetime, timezone
from pathlib import Path


class InvalidConfig(Exception):
    pass


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def read_config(path):
    try:
        original = path.read_bytes()
        config = json.loads(original, object_pairs_hook=unique_object)
    except (OSError, ValueError):
        raise InvalidConfig(f"Cannot read {path} as unique-key JSON.") from None
    if not isinstance(config, dict) or not isinstance(config.get("providers"), dict):
        raise InvalidConfig(f"Expected a providers object in {path}.")
    return original, config


def provider(config, name, path):
    providers = config["providers"]
    value = providers.setdefault(name, {})
    if not isinstance(value, dict):
        raise InvalidConfig(f"Expected a {name} provider object in {path}.")
    return value


def revise_legacy_metadata(config, path, samba_free):
    retired = {"sambanova", "mistral", "llm7", "pollinations", "longcat"}

    def keep(model):
        if not isinstance(model, str):
            return True
        name, separator, _ = model.partition("/")
        return not separator or name.lower() not in retired

    if "believed_free" in config:
        current = config["believed_free"]
        if not isinstance(current, list):
            raise InvalidConfig(f"Expected a believed_free list in {path}.")
        config["believed_free"] = [model for model in current if keep(model)]
    if "free_limits" in config:
        current = config["free_limits"]
        if not isinstance(current, dict):
            raise InvalidConfig(f"Expected a free_limits object in {path}.")
        config["free_limits"] = {model: limits for model, limits in current.items() if keep(model)}
    # The bundled catalog supplies the current model lists and limits. Only
    # change the activation setting when a SambaNova provider already exists.
    if "sambanova" in config["providers"]:
        provider(config, "sambanova", path)["free_tier_enabled"] = samba_free
    if "pollinations" in config["providers"]:
        classic = provider(config, "pollinations", path)
        base = classic.get("base_url")
        if isinstance(base, str) and base.rstrip("/") == "https://text.pollinations.ai/openai":
            classic["base_url"] = "https://text.pollinations.ai/v1"
            if classic.get("models_url") in (None, "", "https://text.pollinations.ai/models"):
                classic["models_url"] = "https://text.pollinations.ai/models"
                classic["models_id_field"] = "name"
            if classic.get("model_filter") is None:
                classic["model_filter"] = ["openai-fast"]


def validate_longcat_endpoint(config, field, path):
    endpoint = config.get(field)
    if endpoint and (
        not isinstance(endpoint, str) or urlsplit(endpoint).hostname != "api.longcat.chat"
    ):
        raise InvalidConfig(f"The existing LongCat provider uses a different endpoint in {path}.")


def retain_longcat_accounts(config, api_key):
    accounts = config.get("accounts")
    keys = config.get("api_keys")
    if not accounts and not keys:
        return
    base = config.get("base_url")
    if not isinstance(base, str) or urlsplit(base).hostname != "api.longcat.chat":
        raise InvalidConfig("The existing llmproxy LongCat accounts use a different endpoint.")
    if accounts:
        if not isinstance(accounts, list):
            raise InvalidConfig("Expected a LongCat accounts list.")
        existing = [item.get("key") if isinstance(item, dict) else item for item in accounts]
        if api_key not in existing:
            accounts.append({"key": api_key})
    elif keys:
        if not isinstance(keys, list):
            raise InvalidConfig("Expected a LongCat api_keys list.")
        if api_key not in keys:
            keys.append(api_key)


def stage(path, prefix, content):
    fd, name = tempfile.mkstemp(prefix=prefix, dir=path.parent)
    pending = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
    except OSError:
        pending.unlink(missing_ok=True)
        raise
    return pending


def save(configs):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    staged = []
    replaced = []
    try:
        for path, original, config in configs:
            if config == json.loads(original):
                print(f"Already current: {path}")
                continue
            payload = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            updated = stage(path, f".{path.name}.staged-", payload)
            staged.append((path, original, updated))
        for path, original, _ in staged:
            if path.read_bytes() != original:
                raise InvalidConfig(f"Concurrent change in {path}. Run again.")
        backups = {}
        for path, original, _ in staged:
            backups[path] = stage(path, f"{path.name}.backup-{timestamp}-", original)
            print(f"Backup: {backups[path]}")
        for path, original, updated in staged:
            if path.read_bytes() != original:
                raise InvalidConfig(f"Concurrent change in {path}. Run again.")
            updated.replace(path)
            replaced.append((path, original))
            print(f"Updated: {path}")
    except (OSError, InvalidConfig):
        for path, original in reversed(replaced):
            try:
                restored = stage(path, f".{path.name}.restore-", original)
                try:
                    restored.replace(path)
                finally:
                    restored.unlink(missing_ok=True)
            except OSError:
                print(f"Restore {path} from its named backup before reloading.", file=sys.stderr)
        raise
    finally:
        for _, _, updated in staged:
            updated.unlink(missing_ok=True)


def main():
    llm_arg, pioc_arg, samba_answer = sys.argv[1:]
    api_key = sys.stdin.readline().strip()
    if not api_key:
        raise InvalidConfig("A LongCat key is required. No changes made.")
    defaults = Path.home() / ".config"
    try:
        llm_path = (Path(llm_arg).expanduser() if llm_arg else defaults / "llmproxy" / "config.json").resolve(strict=True)
        pioc_path = (Path(pioc_arg).expanduser() if pioc_arg else defaults / "pi-openai-compat" / "config.json").resolve(strict=True)
    except (OSError, RuntimeError):
        raise InvalidConfig("Both configs must exist. Use the path flags to select them.") from None
    if not llm_path.is_file() or not pioc_path.is_file():
        raise InvalidConfig("Both config paths must be regular files.")
    if llm_path.samefile(pioc_path):
        raise InvalidConfig("Select two different config files.")
    llm_original, llm = read_config(llm_path)
    pioc_original, pioc = read_config(pioc_path)

    longcat = provider(llm, "longcat", llm_path)
    validate_longcat_endpoint(longcat, "base_url", llm_path)
    retain_longcat_accounts(longcat, api_key)
    longcat.update(
        base_url="https://api.longcat.chat/openai/v1",
        api_key=api_key,
        model_filter=["LongCat-2.5"],
    )
    longcat.pop("models_url", None)
    longcat.pop("models_id_field", None)
    longcat.pop("models_keep_task", None)
    longcat.pop("protocol", None)
    revise_legacy_metadata(llm, llm_path, samba_answer == "true")
    pi_longcat = provider(pioc, "longcat", pioc_path)
    validate_longcat_endpoint(pi_longcat, "baseUrl", pioc_path)
    pi_longcat.update(
        displayName="LongCat API Platform",
        baseUrl="https://api.longcat.chat/openai/v1",
        apiKey=api_key,
        cachedModels=[{
            "id": "LongCat-2.5",
            "contextWindow": 1048576,
            "maxTokens": 262144,
            "input": ["text", "image"],
        }],
    )
    pi_longcat.pop("modelsUrl", None)

    save([(llm_path, llm_original, llm), (pioc_path, pioc_original, pioc)])
    print("LongCat configured in both applications.")
    if "sambanova" in llm["providers"]:
        status = "enabled for a key with no payment method" if samba_answer == "true" else "disabled"
        print(f"SambaNova free routing: {status}.")
    print("\nRedeploy or reload with the commands for your installation:")
    print("  Managed llmproxy: bill-llmproxy-redeploy")
    print("  Desktop Compose (published image): docker compose pull llmproxy && docker compose up -d llmproxy")
    print("  Desktop Compose (source build): docker compose up -d --build llmproxy")
    print("  Desktop Docker (config refresh): docker restart llmproxy")
    print("  Pi: pi update npm:@billjr99/pi-openai-compat, then /reload inside Pi")


try:
    main()
except InvalidConfig as exc:
    print(f"Migration stopped. {exc}", file=sys.stderr)
    sys.exit(1)
except (OSError, UnicodeError, ValueError):
    print("Migration could not complete. Check the config files and any named backups.", file=sys.stderr)
    sys.exit(1)
PY
)
printf '%s\n' "$longcat_migration_key" | python3 -c "$program" "$llmproxy_path" "$pioc_path" "$samba_is_free"
