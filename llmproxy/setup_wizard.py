"""setup_wizard.py — Interactive terminal wizard for configuring llmproxy.

Run via:  llmproxy --setup
or:       python -m llmproxy --setup

In Docker:  docker run -it --rm -v llmproxy_config:/root/.config/llmproxy llmproxy --setup
"""

import getpass
import json
import math

import requests as _requests

from . import USER_AGENT
from .config import (
    BILLING_SUPPORTED_PROVIDERS,
    DEFAULT_SERVER_CONFIG,
    RESERVED_PROVIDER_NAMES,
    get_config_path,
    heal_config,
    is_local_provider,
    is_local_url,
    load_config,
    provider_base_url,
    save_config,
)
from .providers import (
    REASONING_LEVELS as _PROVIDER_REASONING_LEVELS,
)
from .providers import (
    VALID_REASONING_LEVELS as _VALID_REASONING_LEVELS,
)
from .providers import (
    direct_catalog,
    get_provider_free_info,
    get_provider_templates,
    is_local_native_model_id,
)
from .providers import (
    infer_reasoning_level as _infer_reasoning_level,
)

# ---------------------------------------------------------------------------
# Provider templates and free-tier metadata
# ---------------------------------------------------------------------------
# Both data structures are loaded from llmproxy/providers.json (the single
# source of truth). To add, remove, or update a provider — edit that JSON
# file. The scraper at scripts/update_free_models.py keeps the believed_free
# / model_reasoning / free_limits sections current by polling provider docs,
# /models endpoints, community lists, and OpenRouter's :free filter.
#
# DISCLAIMER: free-tier status is best-effort. Provider free tiers change
# without notice — verify with each provider directly before relying on free
# availability in production.

PROVIDER_TEMPLATES: list[dict] = get_provider_templates()
PROVIDER_FREE_INFO: dict[str, dict] = get_provider_free_info()




def _is_local_url(base_url: str) -> bool:
    """URL-only local detection (alias of :func:`llmproxy.config.is_local_url`)."""
    return is_local_url(base_url)


def _prompt_local(base_url: str, existing: dict | None = None) -> bool | None:
    """Ask whether the provider is local; return the value to persist.

    The default answer is the provider's current explicit ``"local"`` flag when
    it has one, else what the URL implies (on for localhost / 127.x / ::1 /
    *.local / Docker host aliases, off otherwise). The answer is stored only
    when it differs from what the URL implies, so an untouched default leaves
    the key out and detection keeps following the URL. Returns ``True`` /
    ``False`` to store, or ``None`` to omit the key.
    """
    url_default = is_local_url(base_url)
    ex_flag = (existing or {}).get("local")
    default = ex_flag if isinstance(ex_flag, bool) else url_default
    print()
    print(_dim("  Local provider: local providers serve the llmproxy/local and"))
    print(_dim("  <level>__local virtuals and are never treated as free-tier cloud."))
    print(_dim("  Defaults on for localhost-style URLs; turn on for a LAN/tailnet host."))
    answer = _confirm("Treat this provider (all its models) as local?", default=default)
    return None if answer == url_default else answer

# ---------------------------------------------------------------------------
# Terminal helpers
# ---------------------------------------------------------------------------

RESET   = "\033[0m"
BOLD    = "\033[1m"
CYAN    = "\033[36m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
RED     = "\033[31m"
DIM     = "\033[2m"


def _h(text: str) -> str:
    return f"{BOLD}{CYAN}{text}{RESET}"


def _ok(text: str) -> str:
    return f"{GREEN}{text}{RESET}"


def _warn(text: str) -> str:
    return f"{YELLOW}{text}{RESET}"


def _err(text: str) -> str:
    return f"{RED}{text}{RESET}"


def _dim(text: str) -> str:
    return f"{DIM}{text}{RESET}"


def _mask_api_key(key: str) -> str:
    return key[:8] + "..." + key[-4:] if len(key) > 12 else "****"


def _prompt(label: str, default: str | None = None, secret: bool = False) -> str:
    """
    Display a prompt and return stripped user input.

    If *secret* is True, use getpass so the value is not echoed.
    If the user presses Enter without input and *default* is provided,
    the default value is returned.
    """
    hint = f" [{_dim(default)}]" if default is not None else ""
    full_label = f"  {label}{hint}: "
    while True:
        try:
            if secret:
                value = getpass.getpass(full_label)
            else:
                value = input(full_label)
        except (EOFError, KeyboardInterrupt):
            print()
            return default or ""
        value = value.strip()
        if value:
            return value
        if default is not None:
            return default
        print(_warn("  This field is required. Please enter a value."))


def _confirm(question: str, default: bool = True) -> bool:
    """Prompt for a yes/no answer, returning a bool."""
    yn = "Y/n" if default else "y/N"
    try:
        answer = input(f"  {question} [{yn}]: ").strip().lower()
    except (EOFError, KeyboardInterrupt, OSError):  # OSError: no usable stdin
        print()
        return default
    if not answer:
        return default
    return answer.startswith("y")


def _pick(options: list[str], label: str = "Choice") -> int | None:
    """
    Present a numbered menu and return the 0-based index of the selection,
    or None if the user cancels.
    """
    for i, opt in enumerate(options, 1):
        print(f"    {_bold_num(i)}. {opt}")
    try:
        raw = input(f"  {label} (or Enter to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if not raw:
        return None
    try:
        idx = int(raw)
        if 1 <= idx <= len(options):
            return idx - 1
    except ValueError:
        pass
    print(_warn("  Invalid selection."))
    return None


def _bold_num(n: int) -> str:
    return f"{BOLD}{n}{RESET}"


def _divider(char: str = "─", width: int = 60) -> str:
    return _dim(char * width)


# ---------------------------------------------------------------------------
# Provider editing
# ---------------------------------------------------------------------------

def admin_key_env_reference(kind: str) -> str:
    """The recommended ``${VAR}`` form for a provider's extra usage key.

    Read from the one table in ``admin_keys``, so a provider added there is asked
    about here too. Only a provider whose usage endpoint needs a key beyond the
    inference key is asked; the reference is stored as written, never the key.
    """
    from .admin_keys import env_reference, needs_extra_key

    if not needs_extra_key(kind):
        return ""
    return env_reference(kind) or ""


def _prompt_admin_api_key(
    provider_name: str,
    existing: dict | None = None,
    *,
    template_key: str | None = None,
) -> str | None:
    """Optionally ask for a usage key, for the providers that need one.

    The ask is driven by the one table in ``admin_keys``: a provider whose usage
    endpoint takes the normal inference key is not asked, and neither is one with
    no documented endpoint. A provider with no usage-only grant (requesty, xai)
    is asked with that said plainly, so nobody makes a broad key just to monitor.
    """
    from .admin_keys import NORMAL_KEY_PROVIDERS, needs_extra_key

    name = (provider_name or "").lower() or (template_key or "").lower()
    supported = (
        name in BILLING_SUPPORTED_PROVIDERS
        or needs_extra_key(name)
        or name in NORMAL_KEY_PROVIDERS
    )
    if not supported:
        return None
    ex_key = (existing or {}).get("admin_api_key", "")
    kind = name
    env_ref = admin_key_env_reference(kind)
    from .admin_keys import ADMIN_KEY_TABLE

    row = ADMIN_KEY_TABLE.get(kind)
    what = row[2] if row else "usage and balance read"
    print()
    print(_dim(f"  A usage key is optional for {kind}. What it can do: {what}."))
    if row:
        print(_dim(f"  Make it at {row[3]}"))
        if row[1] in ("admin", "management"):
            print(_dim("  Use a read-only scope if the provider offers one."))
    if env_ref:
        print(_dim(f"  Recommended: enter the reference {env_ref} and set {env_ref[2:-1]} in"))
        print(_dim("  llmproxy's environment; a ${VAR} reference is stored as-is, never the key."))
    if ex_key:
        masked = _mask_api_key(ex_key)
        print(f"  Admin API key [{_dim(masked)}] (Enter to keep, 'none' to clear, or paste new key):")
        try:
            new_key = getpass.getpass(
                f"  Admin API key for billing data (optional, Enter to skip; e.g. {env_ref}): ").strip()
        except (EOFError, KeyboardInterrupt, OSError):
            print()
            new_key = ""
        if not new_key:
            return ex_key
        if new_key.lower() in ("none", "clear", "off"):
            return None
        return new_key
    try:
        key = getpass.getpass(
            f"  Admin API key for billing data (optional, Enter to skip; e.g. {env_ref}): "
        ).strip()
    except (EOFError, KeyboardInterrupt, OSError):
        print()
        key = ""
    return key or None


def _prompt_budget(existing: dict | None = None) -> tuple[float | int | None, float | None]:
    """Prompt any provider setup for an optional monthly USD budget and warn fraction.

    Returns (monthly_budget_usd, budget_warn_fraction). Skipped answers return None
    so callers leave omitted fields out of config.json completely.
    """
    ex = existing or {}
    ex_budget = ex.get("monthly_budget_usd")
    ex_warn = ex.get("budget_warn_fraction")
    print()
    while True:
        hint = f" [current: {ex_budget}; 'none' to remove]" if ex_budget is not None else ""
        try:
            raw = input(f"  Monthly budget in USD (optional, Enter for no limit){hint}: ").strip()
        except (EOFError, KeyboardInterrupt, OSError):
            print()
            raw = ""
        if not raw:
            if ex_budget is not None:
                budget: float | int | None = ex_budget
                break
            return None, None
        if raw.lower() in ("none", "clear", "unlimited", "off"):
            return None, None
        try:
            num = float(raw)
        except ValueError:
            print(_warn("  Please enter a valid non-negative number (e.g. 100 or 25.50)."))
            continue
        if not math.isfinite(num) or num < 0:
            print(_warn("  Monthly budget must be a finite number >= 0."))
            continue
        budget = int(num) if raw.isdigit() else num
        break

    while True:
        warn_hint = f" [current: {ex_warn}]" if ex_warn is not None else ""
        try:
            wraw = input(f"  Warn at what fraction of the budget? (optional, Enter for 0.75){warn_hint}: ").strip()
        except (EOFError, KeyboardInterrupt, OSError):
            print()
            wraw = ""
        if not wraw:
            return budget, ex_warn
        try:
            wnum = float(wraw)
        except ValueError:
            print(_warn("  Please enter a decimal fraction between 0 and 1 (e.g. 0.75)."))
            continue
        if not math.isfinite(wnum) or not (0.0 < wnum < 1.0):
            print(_warn("  Warn fraction must be strictly between 0 and 1 (e.g. 0.75)."))
            continue
        return budget, wnum


def _edit_provider(name: str, existing: dict | None = None) -> dict:
    """
    Interactively collect or update a provider configuration.

    Parameters
    ----------
    name : str
        The provider's key/prefix name.
    existing : dict, optional
        Pre-existing values to show as defaults.

    Returns
    -------
    dict
        Provider configuration with keys: base_url, api_key, model_filter.
    """
    ex = existing or {}
    print()
    print(_h(f"  Provider: {name}"))
    print()

    base_url = _prompt(
        "Base URL",
        default=ex.get("base_url", "https://api.openai.com/v1"),
    )

    # API key: optional (e.g. Ollama does not require one)
    existing_key = ex.get("api_key", "")
    print()
    print(_dim("  API Key: required for cloud providers (OpenAI, OpenRouter, etc.)."))
    print(_dim("  Leave blank for providers that do not need authentication (e.g. Ollama)."))
    if existing_key:
        masked = _mask_api_key(existing_key)
        print(f"  API Key  [{_dim(masked)}] (press Enter to keep, or type new key):")
        try:
            new_key = getpass.getpass("  API Key (optional): ").strip()
        except (EOFError, KeyboardInterrupt):
            new_key = ""
        api_key = new_key if new_key else existing_key
    else:
        print("  API Key (optional): ", end="", flush=True)
        try:
            api_key = getpass.getpass("").strip()
        except (EOFError, KeyboardInterrupt):
            api_key = ""

    # Model filter
    existing_filter = ex.get("model_filter")
    current_filter_str = ", ".join(existing_filter) if existing_filter else ""
    print()
    print(_dim("  Model filter: comma-separated list of upstream model IDs to allow."))
    print(_dim("  Leave blank to permit all models from this provider."))
    filter_raw = _prompt(
        "Model filter",
        default=current_filter_str if current_filter_str else None or "",
    )
    if filter_raw.strip():
        model_filter = [m.strip() for m in filter_raw.split(",") if m.strip()]
    else:
        model_filter = None

    local = _prompt_local(base_url, ex)
    admin_api_key = _prompt_admin_api_key(name, ex)
    monthly_budget, warn_fraction = _prompt_budget(ex)

    # Start from the existing provider and overwrite only what the prompts
    # collected. Rebuilding from a fixed key set silently drops protocol,
    # models_url, models_id_field, models_keep_task and any other key a
    # template or a hand-edit put there, which turns a working provider into
    # one that speaks the wrong dialect or discovers nothing.
    cfg = dict(ex)
    cfg.update({
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "model_filter": model_filter,
    })
    # A cleared answer must remove the key: leaving the old value in place makes
    # "none" / an empty admin key a no-op, so the setting cannot be turned off.
    if admin_api_key:
        cfg["admin_api_key"] = admin_api_key
    else:
        cfg.pop("admin_api_key", None)
    if monthly_budget is not None:
        cfg["monthly_budget_usd"] = monthly_budget
        if warn_fraction is not None:
            cfg["budget_warn_fraction"] = warn_fraction
    else:
        cfg.pop("monthly_budget_usd", None)
        cfg.pop("budget_warn_fraction", None)
    if local is not None:
        cfg["local"] = local
    elif ex.get("local") is not None and is_local_url(base_url):
        # Answer equals what the URL implies: the key is redundant, so drop it
        # and let detection keep following the URL.
        cfg.pop("local", None)
    if "free_tier_enabled" in ex:
        cfg["free_tier_enabled"] = ex["free_tier_enabled"]
    return cfg


# ---------------------------------------------------------------------------
# Server settings
# ---------------------------------------------------------------------------

def _edit_server(existing: dict) -> dict:
    """Interactively update server-level settings."""
    print()
    print(_h("  Server Settings"))
    print()

    host = _prompt("Bind host", default=existing.get("host", DEFAULT_SERVER_CONFIG["host"]))
    port_str = _prompt("Port", default=str(existing.get("port", DEFAULT_SERVER_CONFIG["port"])))
    try:
        port = int(port_str)
    except ValueError:
        print(_warn("  Invalid port; using 8080."))
        port = 8080

    log_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
    current_level = existing.get("log_level", "INFO")
    print()
    print(f"  Log level (current: {_ok(current_level)}):")
    for i, lvl in enumerate(log_levels, 1):
        marker = " <--" if lvl == current_level else ""
        print(f"    {_bold_num(i)}. {lvl}{_dim(marker)}")
    level_raw = input("  Choice (Enter to keep current): ").strip()
    if level_raw.isdigit() and 1 <= int(level_raw) <= len(log_levels):
        log_level = log_levels[int(level_raw) - 1]
    else:
        log_level = current_level

    req_timeout = _prompt(
        "Request timeout (seconds, non-streaming)",
        default=str(existing.get("request_timeout", DEFAULT_SERVER_CONFIG["request_timeout"])),
    )
    stream_timeout = _prompt(
        "Stream timeout (seconds)",
        default=str(existing.get("stream_timeout", DEFAULT_SERVER_CONFIG["stream_timeout"])),
    )

    try:
        req_timeout = int(req_timeout)
    except ValueError:
        req_timeout = DEFAULT_SERVER_CONFIG["request_timeout"]
    try:
        stream_timeout = int(stream_timeout)
    except ValueError:
        stream_timeout = DEFAULT_SERVER_CONFIG["stream_timeout"]

    # Carry every key the prompts did not ask about: a server block can hold an
    # auth token, TLS paths or CORS settings, and rebuilding from the five
    # prompted keys would delete them from config.json.
    cfg = dict(existing)
    cfg.update({
        "host": host,
        "port": port,
        "log_level": log_level,
        "request_timeout": req_timeout,
        "stream_timeout": stream_timeout,
    })
    return cfg


# ---------------------------------------------------------------------------
# Template-based provider setup
# ---------------------------------------------------------------------------

def _setup_from_template(providers: dict) -> tuple[str, dict] | None:
    """
    Interactively guide the user through adding a provider from a template.

    Returns (provider_key, provider_cfg) on success, or None if the user
    cancels.
    """
    print()
    print(_h("  Quick setup — choose a provider template:"))
    print()
    names = [t["display"] for t in PROVIDER_TEMPLATES]
    idx = _pick(names, label="Template")
    if idx is None:
        return None

    tmpl = PROVIDER_TEMPLATES[idx]
    print()
    print(_h(f"  Template: {tmpl['display']}"))
    print()
    print(_dim(f"  Base URL : {tmpl['base_url']}"))
    print()

    # Confirm provider name first so we can look up any existing key below.
    provider_key = _prompt("Provider name (used as prefix in model IDs)", default=tmpl["key"])
    if provider_key in RESERVED_PROVIDER_NAMES:
        print(_warn(f"  {provider_key!r} is a reserved provider namespace. Choose a different name."))
        return None

    existing = providers.get(provider_key)
    if existing:
        print(_warn(f"\n  Provider '{provider_key}' already exists. It will be overwritten."))
        if not _confirm("Overwrite?", default=False):
            return None

    base_url = tmpl["base_url"]

    # Servers whose address depends on the install (Docker Model Runner on the
    # host vs. inside a container) offer the template URL as an editable default.
    if tmpl.get("url_prompt"):
        base_url = _prompt("Base URL", default=base_url) or base_url

    # Some templates require an account ID to be substituted into the URL.
    if tmpl.get("account_id_required"):
        acct_hint = tmpl.get("account_id_hint", "")
        acct_label = tmpl.get("account_id_label", "Account ID")
        print()
        print(_dim("  The base URL contains a placeholder for an account ID."))
        if acct_hint:
            print(_dim(f"  {acct_hint}"))
        account_id = _prompt(acct_label)
        base_url = base_url.replace("{account_id}", account_id)
        if not tmpl.get("gateway_id_required"):
            print(_dim(f"  Resolved URL: {base_url}"))
            print()

    # Some templates also require a gateway / workspace ID.
    if tmpl.get("gateway_id_required"):
        gw_hint = tmpl.get("gateway_id_hint", "")
        gw_label = tmpl.get("gateway_id_label", "Gateway ID")
        if not tmpl.get("account_id_required"):
            print()
            print(_dim("  The base URL contains a placeholder for a gateway ID."))
        if gw_hint:
            print(_dim(f"  {gw_hint}"))
        gateway_id = _prompt(gw_label)
        base_url = base_url.replace("{gateway_id}", gateway_id)
        print(_dim(f"  Resolved URL: {base_url}"))
        print()

    # API key — preserve the existing key if the user submits an empty value.
    existing_key = (existing or {}).get("api_key", "")
    if tmpl.get("key_hint") and not existing_key:
        print(_dim(f"  {tmpl['key_hint']}"))
    if existing_key:
        masked = _mask_api_key(existing_key)
        print(f"  API Key [{_dim(masked)}] (press Enter to keep): ", end="", flush=True)
    elif tmpl.get("key_required"):
        print("  API Key (required): ", end="", flush=True)
    else:
        print("  API Key (optional): ", end="", flush=True)
    try:
        new_key = getpass.getpass("").strip()
    except (EOFError, KeyboardInterrupt):
        new_key = ""
    api_key = new_key if new_key else existing_key

    # Seed the filter from the template. A provider that publishes no catalog
    # contributes nothing without it, because discovery finds nothing to
    # synthesize from; one whose catalog carries ids that cannot
    # serve completions (Agnes AI's image and video models) would otherwise put
    # them in the rotation. Templates without a curated list still get None,
    # which means "allow everything the catalog returns"; an empty list means no
    # model is enabled until the user names one.
    template_filter = tmpl.get("example_model_filter")
    cfg = {
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "model_filter": None if template_filter is None else list(template_filter),
    }
    # Carry forward optional model-discovery overrides for providers whose
    # /models endpoint lives at a non-standard path / shape (e.g. GitHub's
    # catalog, Cloudflare's models/search). Substitute the same account/gateway
    # ids that were resolved into the base URL above.
    if tmpl.get("models_url"):
        models_url = tmpl["models_url"]
        if tmpl.get("account_id_required"):
            models_url = models_url.replace("{account_id}", account_id)
        if tmpl.get("gateway_id_required"):
            models_url = models_url.replace("{gateway_id}", gateway_id)
        cfg["models_url"] = models_url
    if tmpl.get("models_id_field"):
        cfg["models_id_field"] = tmpl["models_id_field"]
    if tmpl.get("models_keep_task"):
        cfg["models_keep_task"] = tmpl["models_keep_task"]
    # Non-OpenAI upstreams (native Anthropic Messages, Gemini generateContent)
    # carry a protocol so the proxy translates requests/responses for them.
    protocol = tmpl.get("protocol")
    choices = tmpl.get("protocol_choices") or []
    if len(choices) > 1:
        # One provider, several APIs on the same key (OpenAI: chat/completions
        # or Responses): ask once instead of shipping a template per protocol.
        print()
        idx = _pick(choices, label=f"Protocol (Enter for {choices[0]})")
        protocol = choices[idx] if idx is not None else choices[0]
    if protocol and protocol != "openai":
        cfg["protocol"] = protocol
    # A provider-wide free quota only counts once it is on the config entry,
    # which is where the loadbalanced virtual looks for it.
    if tmpl.get("free_allowance"):
        cfg["free_allowance"] = dict(tmpl["free_allowance"])
    if tmpl.get("expose_to_virtual_models") is False:
        cfg["expose_to_virtual_models"] = (existing or {}).get("expose_to_virtual_models", False)
    if tmpl["key"] == "sambanova":
        has_payment = _confirm(
            "Does your SambaNova account have a payment method linked?",
            default=not (existing or {}).get("free_tier_enabled", False),
        )
        cfg["free_tier_enabled"] = not has_payment
    local = _prompt_local(cfg["base_url"], existing)
    if local is not None:
        cfg["local"] = local
    admin_api_key = _prompt_admin_api_key(
        provider_key, existing, template_key=tmpl.get("key"),
    )
    if admin_api_key:
        cfg["admin_api_key"] = admin_api_key
    monthly_budget, warn_fraction = _prompt_budget(existing)
    if monthly_budget is not None:
        cfg["monthly_budget_usd"] = monthly_budget
        if warn_fraction is not None:
            cfg["budget_warn_fraction"] = warn_fraction
    return provider_key, cfg


# ---------------------------------------------------------------------------
# Scrollable model picker (queries providers directly)
# ---------------------------------------------------------------------------

_PAGE_SIZE = 20
# Levels a user may assign by hand, in canonical order. Derived from
# providers.REASONING_LEVELS rather than restated, and excluding the computed
# overlay tiers (flagship), whose membership the scraper owns.
_REASONING_LEVELS = tuple(
    lvl for lvl in _PROVIDER_REASONING_LEVELS if lvl in _VALID_REASONING_LEVELS
)
_CAPABILITIES = ("tools", "vision", "reasoning", "json")


def _fetch_provider_models_direct(providers: dict) -> list[tuple[str, str]]:
    """
    Query every configured provider's /models endpoint directly and return a
    flat list of (provider_name, upstream_model_id) tuples.  Providers that
    are unreachable are skipped with a warning.
    """
    results: list[tuple[str, str]] = []
    for provider_name, provider_cfg in providers.items():
        # The routing metadata picker must not offer paid direct-only models.
        if direct_catalog(provider_base_url(provider_cfg)):
            continue
        base_url = provider_cfg.get("base_url", "").rstrip("/")
        api_key = provider_cfg.get("api_key", "")
        model_filter = provider_cfg.get("model_filter")
        # Honor the same per-provider discovery overrides the server uses, so
        # providers with a non-standard catalog (GitHub, Cloudflare Workers AI)
        # show up in the picker too.
        url = provider_cfg.get("models_url") or f"{base_url}/models"
        id_field = provider_cfg.get("models_id_field") or "id"
        keep_task = provider_cfg.get("models_keep_task")
        try:
            resp = _requests.get(
                url,
                # Omit Authorization when there is no key: keyless local
                # servers (Magnitude on the same machine) need none.
                headers={
                    **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                    "Content-Type": "application/json",
                    "User-Agent": USER_AGENT,
                },
                timeout=10,
            )
            resp.raise_for_status()
            body = resp.json()
            raw = body if isinstance(body, list) else (body.get("data") or body.get("result", []))
            for m in raw:
                uid = m.get(id_field, "")
                if not uid or (model_filter is not None and uid not in model_filter):
                    continue
                if keep_task is not None:
                    task = m.get("task")
                    task_name = task.get("name", "") if isinstance(task, dict) else ""
                    if task_name.lower() != keep_task.lower():
                        continue
                results.append((provider_name, uid))
        except Exception as exc:
            print(_warn(f"  Could not reach '{provider_name}': {exc}"))
            if model_filter:
                print(_dim(f"  /models unavailable; using model_filter as fallback ({len(model_filter)} model(s))."))
                results.extend((provider_name, uid) for uid in model_filter)
    return results


def _pick_model_scrollable(
    providers: dict,
    prompt: str = "Select a model",
    exclude: set | None = None,
) -> str | None:
    """
    Fetch models from all configured providers and show a paginated, filterable
    numbered list.

    Returns the selected entry as "provider_name/upstream_model_id", or None if
    the user cancels.

    Navigation:
      <number>   — select that entry
      n / p      — next / previous page
      <text>     — narrow the list to entries whose provider or model ID contains
                   the text (re-type or press Enter on empty to reset)
      Enter      — cancel (when input is blank and no filter is active)
    """
    exclude = exclude or set()

    print()
    print(_dim("  Fetching models from configured providers…"))
    raw_models = _fetch_provider_models_direct(providers)
    if not raw_models:
        print(_warn("  No models found. Check that your providers are reachable."))
        return None

    # Remove already-listed entries so the picker shows only new additions.
    all_models = [(pn, uid) for pn, uid in raw_models
                  if f"{pn}/{uid}" not in exclude and uid not in exclude]

    if not all_models:
        print(_warn("  All models are already in the list."))
        return None

    active = list(all_models)
    filter_str = ""
    page = 0

    while True:
        total = len(active)
        total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE)
        page = max(0, min(page, total_pages - 1))
        start = page * _PAGE_SIZE
        page_slice = active[start: start + _PAGE_SIZE]

        print()
        header = f"  {prompt}"
        if filter_str:
            header += f"  {_dim(f'[filter: {filter_str!r}]')}"
        header += f"  {_dim(f'({total} entries, page {page+1}/{total_pages})')}"
        print(_h(header))
        print()

        for i, (pn, uid) in enumerate(page_slice, start + 1):
            print(f"    {_bold_num(i):>4}.  {pn}/{uid}")

        print()
        nav_hints = []
        if page < total_pages - 1:
            nav_hints.append("n=next")
        if page > 0:
            nav_hints.append("p=prev")
        if filter_str:
            nav_hints.append("r=reset filter")
        nav = ("  [" + "  " .join(nav_hints) + "]  ") if nav_hints else "  "

        try:
            raw = input(f"{nav}Number, text to filter, or Enter to cancel: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if not raw:
            if filter_str:
                # Reset filter
                active = list(all_models)
                filter_str = ""
                page = 0
                continue
            return None

        low = raw.lower()

        if low == "n" and page < total_pages - 1:
            page += 1
            continue
        if low == "p" and page > 0:
            page -= 1
            continue
        if low == "r":
            active = list(all_models)
            filter_str = ""
            page = 0
            continue

        # Numeric selection
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(active):
                pn, uid = active[idx - 1]
                chosen = f"{pn}/{uid}"
                print(_ok(f"  Selected: {chosen}"))
                return chosen
            print(_warn(f"  Number out of range (1–{len(active)})."))
            continue

        # Text filter / narrow
        narrowed = [(pn, uid) for pn, uid in active
                    if low in uid.lower() or low in pn.lower()]
        if not narrowed:
            print(_warn(f"  No entries match '{raw}'."))
            continue
        if len(narrowed) == 1:
            pn, uid = narrowed[0]
            chosen = f"{pn}/{uid}"
            print(_ok(f"  Selected: {chosen}"))
            return chosen
        # Narrow the list
        active = narrowed
        filter_str = raw
        page = 0


# ---------------------------------------------------------------------------
# Model-tags menu (believed_free + model_reasoning)
# ---------------------------------------------------------------------------

def _edit_model_tags(config: dict, providers: dict) -> bool:
    """
    Interactive sub-menu for managing believed_free and model_reasoning.
    Returns True if the config was modified.
    """
    modified = False

    while True:
        believed_free: list = config.setdefault("believed_free", [])
        reasoning: dict = config.setdefault("model_reasoning", {})
        capabilities: dict = config.setdefault("model_capabilities", {})

        print()
        print(_divider())
        print(_h("  Model Tags"))
        print()
        print(f"  {_dim('believed_free:')}      {len(believed_free)} entr{'y' if len(believed_free)==1 else 'ies'}")
        print(f"  {_dim('model_reasoning:')}    {len(reasoning)} entr{'y' if len(reasoning)==1 else 'ies'}")
        print(f"  {_dim('model_capabilities:')} {len(capabilities)} entr{'y' if len(capabilities)==1 else 'ies'}")
        print()

        options = [
            "Add model to believed_free",
            "Remove model from believed_free",
            f"Tag model with reasoning level  ({' / '.join(_REASONING_LEVELS)})",
            "Remove reasoning tag from model",
            "Tag model with capabilities  (tools / vision / reasoning / json)",
            "Remove capability tag from model",
            "View current tags",
            "Back to main menu",
        ]
        choice = _pick(options, label="Option")
        if choice is None or choice == 7:
            break

        # ── Add to believed_free ───────────────────────────────────
        if choice == 0:
            if not providers:
                print(_warn("  No providers configured — add a provider first."))
                continue
            entry = _pick_model_scrollable(
                providers,
                prompt="Add to believed_free — pick a model",
                exclude=set(believed_free),
            )
            if entry:
                believed_free.append(entry)
                config["believed_free"] = believed_free
                print(_ok(f"  Added '{entry}' to believed_free."))
                modified = True

        # ── Remove from believed_free ──────────────────────────────────
        elif choice == 1:
            if not believed_free:
                print(_warn("  believed_free is empty."))
                continue
            print()
            print(_h("  Remove from believed_free:"))
            idx = _pick(believed_free)
            if idx is None:
                continue
            removed = believed_free.pop(idx)
            config["believed_free"] = believed_free
            print(_ok(f"  Removed '{removed}' from believed_free."))
            modified = True

        # ── Tag model with reasoning level ───────────────────────────
        elif choice == 2:
            if not providers:
                print(_warn("  No providers configured — add a provider first."))
                continue
            entry = _pick_model_scrollable(
                providers,
                prompt="Tag with reasoning level — pick a model",
                exclude=set(reasoning.keys()),
            )
            if not entry:
                continue
            print()
            print(f"  Reasoning level for {_ok(entry)}:")
            level_idx = _pick(list(_REASONING_LEVELS), label="Level")
            if level_idx is None:
                continue
            level = _REASONING_LEVELS[level_idx]
            reasoning[entry] = level
            config["model_reasoning"] = reasoning
            print(_ok(f"  Tagged '{entry}' as '{level}'."))
            modified = True

        # ── Remove reasoning tag ────────────────────────────────────
        elif choice == 3:
            if not reasoning:
                print(_warn("  model_reasoning is empty."))
                continue
            print()
            print(_h("  Remove reasoning tag:"))
            entries = [f"{k}  →  {v}" for k, v in reasoning.items()]
            idx = _pick(entries)
            if idx is None:
                continue
            key = list(reasoning.keys())[idx]
            del reasoning[key]
            config["model_reasoning"] = reasoning
            print(_ok(f"  Removed reasoning tag for '{key}'."))
            modified = True

        # ── Tag model with capabilities ─────────────────────────────
        elif choice == 4:
            if not providers:
                print(_warn("  No providers configured — add a provider first."))
                continue
            entry = _pick_model_scrollable(
                providers,
                prompt="Tag with capabilities — pick a model",
            )
            if not entry:
                continue
            existing_caps = capabilities.get(entry, [])
            print()
            print(f"  Toggle capabilities for {_ok(entry)} "
                  f"(currently: {', '.join(existing_caps) or 'none'}):")
            selected = []
            for cap in _CAPABILITIES:
                if _confirm(f"  Supports '{cap}'?", default=(cap in existing_caps)):
                    selected.append(cap)
            if selected:
                capabilities[entry] = selected
                config["model_capabilities"] = capabilities
                print(_ok(f"  Tagged '{entry}' with: {', '.join(selected)}."))
            elif entry in capabilities:
                del capabilities[entry]
                config["model_capabilities"] = capabilities
                print(_ok(f"  Cleared capabilities for '{entry}'."))
            modified = True

        # ── Remove capability tag ───────────────────────────────────
        elif choice == 5:
            if not capabilities:
                print(_warn("  model_capabilities is empty."))
                continue
            print()
            print(_h("  Remove capability tag:"))
            entries = [f"{k}  →  {', '.join(v)}" for k, v in capabilities.items()]
            idx = _pick(entries)
            if idx is None:
                continue
            key = list(capabilities.keys())[idx]
            del capabilities[key]
            config["model_capabilities"] = capabilities
            print(_ok(f"  Removed capability tag for '{key}'."))
            modified = True

        # ── View current tags ──────────────────────────────────────
        elif choice == 6:
            print()
            print(_h("  believed_free:"))
            if believed_free:
                for entry in believed_free:
                    print(f"    • {entry}")
            else:
                print(_dim("    (empty)"))
            print()
            print(_h("  model_reasoning:"))
            if reasoning:
                for k, v in reasoning.items():
                    print(f"    {v:<14}  {k}")
            else:
                print(_dim("    (empty)"))
            print()
            print(_h("  model_capabilities:"))
            if capabilities:
                for k, v in capabilities.items():
                    print(f"    {', '.join(v):<24}  {k}")
            else:
                print(_dim("    (empty)"))
            print()

    return modified


# ---------------------------------------------------------------------------
# Free-tier auto-population helpers
# ---------------------------------------------------------------------------

def _offer_free_tier_auto_populate(provider_key: str, config: dict) -> bool:
    """Deliberately a no-op; kept so the quick-setup flow needs no guard.

    This used to copy providers.json's free-tier sections into the new
    config.json. Copying them is what froze them: the data never moved again,
    and a deployment could end up routing on capability tags years out of date.

    The runtime now reads providers.json directly as the defaults layer, with
    routing_metadata.json above it kept current by its own refresh cadence, and
    config.json holding only what the user chose to override. So there is
    nothing to populate — the data is already in effect the moment the provider
    is configured, and it stays current on its own.

    The model-tags menu still writes these keys, which is correct: anything set
    there is a deliberate override and outranks both lower layers.
    """
    return False



def _auto_register_local_models(provider_key: str, provider_cfg: dict, config: dict) -> bool:
    """
    Fetch models from a localhost provider and register unprefixed ones into
    model_reasoning.  Called automatically — no user prompt.

    Local models are NOT added to believed_free: they have their own dedicated
    virtual-endpoint family (llmproxy/local, llmproxy/<level>__local) keyed on
    the provider's base_url hostname, so the "free" axis is irrelevant for
    them.  See README → "The `local` virtual model".

    Only locally-native models are considered: unprefixed IDs, or a runner
    namespace such as Docker Model Runner's ai/llama3.2. Other '/' IDs (e.g.
    openai/gpt-4o piped through OpenWebUI) are skipped.
    Returns True if the config was modified.
    """
    base_url = provider_cfg.get("base_url", "").rstrip("/")
    api_key = provider_cfg.get("api_key", "")
    try:
        resp = _requests.get(
            f"{base_url}/models",
            headers={**({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                     "User-Agent": USER_AGENT},
            timeout=8,
        )
        resp.raise_for_status()
        raw_models = [m.get("id", "") for m in resp.json().get("data", [])]
    except Exception as exc:
        print(_warn(f"  Could not reach '{provider_key}' to fetch models: {exc}"))
        return False

    existing_mr: dict = config.setdefault("model_reasoning", {})

    added_reasoning = 0
    for model_id in raw_models:
        if not is_local_native_model_id(model_id):
            continue
        qualified = f"{provider_key}/{model_id}"
        if qualified not in existing_mr:
            existing_mr[qualified] = _infer_reasoning_level(model_id)
            added_reasoning += 1

    if added_reasoning:
        print(_ok(
            f"  Auto-registered {added_reasoning} local model(s) from {provider_key} "
            f"into model_reasoning (eligible via llmproxy/local and llmproxy/<level>__local)."
        ))
        return True

    print(_dim(f"  No new local models found from {provider_key}."))
    return False


# ---------------------------------------------------------------------------
# Main wizard entry point
# ---------------------------------------------------------------------------

def run_setup(config_path: str | None = None) -> None:
    """
    Launch the interactive setup wizard.

    Loads any existing configuration as defaults, then writes the updated
    configuration back to disk on exit.

    Parameters
    ----------
    config_path : str, optional
        Explicit path override for the config file location.
    """
    resolved_path = get_config_path(config_path)
    config = load_config(config_path, force_reload=True)
    providers: dict = config.setdefault("providers", {})
    server_cfg: dict = config.setdefault("server", dict(DEFAULT_SERVER_CONFIG))

    print()
    print(_h("╔══════════════════════════════════════════╗"))
    print(_h("║          llmproxy  Setup Wizard          ║"))
    print(_h("╚══════════════════════════════════════════╝"))
    print()
    print(f"  Config file: {_ok(str(resolved_path))}")
    print()

    # Backfill template-derived provider fields missing from older configs
    # (e.g. models_url). Auto-fixes are reported and folded into the pending
    # changes so they persist on save; fields we can't reconstruct are warned
    # about so the user can repair them by editing the relevant provider.
    config, healed, heal_messages = heal_config(config)
    for level, text in heal_messages:
        print(_ok(f"  {text}") if level == "info" else _warn(f"  {text}"))
    if heal_messages:
        print()

    _show_summary(providers, server_cfg)

    modified = healed

    while True:
        print()
        print(_divider())
        print(_h("  Main Menu"))
        print()
        options = [
            "Quick setup from template",
            "Add / edit a provider (manual)",
            "Remove a provider",
            "Configure server settings",
            "Manage model tags  (believed_free / reasoning levels)",
            "View current configuration (JSON)",
            "Save and exit",
            "Exit without saving",
        ]
        choice = _pick(options, label="Option")
        if choice is None:
            continue

        if choice == 0:
            # Quick setup from template
            result = _setup_from_template(providers)
            if result is not None:
                name, cfg = result
                providers[name] = cfg
                print()
                print(_ok(f"  Provider '{name}' configured from template."))
                # Free-tier auto-populate is only meaningful for cloud providers
                # (provider grace tiers). Local providers use the /local family
                # and must never land in believed_free / free_limits.
                if is_local_provider(cfg):
                    _auto_register_local_models(name, cfg, config)
                else:
                    if _offer_free_tier_auto_populate(name, config):
                        pass  # modified flag set below
                modified = True

        elif choice == 1:
            # Add / edit provider (manual)
            print()
            provider_names = list(providers.keys())
            if provider_names:
                print(_h("  Existing providers:"))
                for p in provider_names:
                    print(f"    • {p}")
                print()
            name = _prompt("Provider name (e.g. openrouter, openai, ollama)")
            if not name:
                continue
            if name in RESERVED_PROVIDER_NAMES:
                print(_warn(f"  {name!r} is a reserved provider namespace. Choose a different name."))
                continue
            existing = providers.get(name)
            if existing:
                print(_warn(f"\n  Provider '{name}' already exists. Editing."))
            cfg = _edit_provider(name, existing)
            providers[name] = cfg
            print()
            print(_ok(f"  Provider '{name}' configured."))
            # Same split as above — local providers skip the free-tier prompt.
            if is_local_provider(cfg):
                _auto_register_local_models(name, cfg, config)
            else:
                if _offer_free_tier_auto_populate(name, config):
                    pass  # modified flag set below
            modified = True

        elif choice == 2:
            # Remove provider
            provider_names = list(providers.keys())
            if not provider_names:
                print(_warn("  No providers configured yet."))
                continue
            print()
            print(_h("  Select provider to remove:"))
            idx = _pick(provider_names)
            if idx is None:
                continue
            name = provider_names[idx]
            if _confirm(f"Remove provider '{name}'?", default=False):
                del providers[name]
                print(_ok(f"  Provider '{name}' removed."))
                modified = True

        elif choice == 3:
            # Server settings
            config["server"] = _edit_server(server_cfg)
            server_cfg = config["server"]
            print(_ok("  Server settings updated."))
            modified = True

        elif choice == 4:
            # Model tags
            if _edit_model_tags(config, providers):
                modified = True

        elif choice == 5:
            # View config
            print()
            print(_h("  Current configuration:"))
            print()
            display = _redact_config(config)
            print(json.dumps(display, indent=2))

        elif choice == 6:
            # Save and exit
            if save_config(config, config_path):
                print(_ok("  Configuration saved. Exiting setup."))
            else:
                print(_err("  Failed to save configuration. Check permissions."))
            break

        elif choice == 7:
            # Exit without saving
            if modified and not _confirm("You have unsaved changes. Exit anyway?", default=False):
                continue
            print("  Exiting without saving.")
            break

    print()


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _show_summary(providers: dict, server_cfg: dict) -> None:
    if not providers:
        print(_warn("  No providers configured yet."))
    else:
        print(_h("  Configured providers:"))
        for name, cfg in providers.items():
            base = cfg.get("base_url", "(none)")
            key  = cfg.get("api_key", "")
            filt = cfg.get("model_filter")
            key_display = (key[:8] + "...") if key else _warn("(no key)")
            filt_display = ", ".join(filt) if filt else _dim("(all models)")
            print(f"    {BOLD}{name}{RESET}")
            print(f"       base_url:     {base}")
            print(f"       api_key:      {key_display}")
            if cfg.get("admin_api_key"):
                print(f"       admin_key:    {_mask_api_key(cfg['admin_api_key'])}")
            if cfg.get("monthly_budget_usd") is not None:
                wf = cfg.get("budget_warn_fraction", 0.75)
                print(f"       budget_usd:   ${cfg['monthly_budget_usd']} (warn at {wf:.0%})")
            print(f"       model_filter: {filt_display}")
    print()
    print(_h("  Server:"))
    print(f"    host:      {server_cfg.get('host', '0.0.0.0')}")
    print(f"    port:      {server_cfg.get('port', 8080)}")
    print(f"    log_level: {server_cfg.get('log_level', 'INFO')}")


def _redact_config(config: dict) -> dict:
    """Return a copy of config with API keys masked for display."""
    import copy
    display = copy.deepcopy(config)
    for _name, cfg in display.get("providers", {}).items():
        if not isinstance(cfg, dict):
            continue
        key = cfg.get("api_key", "")
        if key:
            cfg["api_key"] = _mask_api_key(key)
        admin_key = cfg.get("admin_api_key", "")
        if admin_key:
            cfg["admin_api_key"] = _mask_api_key(admin_key)
    return display
