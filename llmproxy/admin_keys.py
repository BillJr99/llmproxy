"""admin_keys.py — which providers need a key beyond the inference key, and why.

Slice 4's one table. The wizard, ``scripts/add_provider.sh``, the admin page and
the docs all read it, so a provider's key is described once.

**The rule Bill set:** an admin key is recommended as a ``${VAR}`` reference and
the variable is set where llmproxy runs. The key itself is never written into
``config.json``, never printed, and never stored by this module. The table holds
the variable NAME and the official page where the key is made.

The per-provider rows come from ``docs/USAGE_SOURCES.md``, whose ``key needed``
column says whether the usage endpoint takes the normal key, an admin key, a
management key, an IAM role, or nothing. The variable names below are the ones
the monitor and Hermes already use.
"""

from __future__ import annotations

# provider -> (variable name, kind, permission, official page where it is made)
# kind is `admin`, `management`, `selector` (not a secret) or `multi` (two parts).
ADMIN_KEY_TABLE: dict[str, tuple[str, str, str, str]] = {
    "openai": ("OPENAI_ADMIN_KEY", "admin",
               "Organization usage and cost read",
               "https://platform.openai.com/settings/organization/admin-keys"),
    "anthropic": ("ANTHROPIC_ADMIN_KEY", "admin",
                  "Organization Usage and Cost API (not a workspace-only key)",
                  "https://platform.claude.com/keys/admin-keys"),
    "aihubmix": ("AIHUBMIX_MANAGEMENT_KEY", "management",
                 "System Access Token for current-user metadata (read-only)",
                 "https://aihubmix.com/setting"),
    "openrouter": ("OPENROUTER_MANAGEMENT_KEY", "management",
                   "Account credits read; use organization scope and Read-only",
                   "https://openrouter.ai/settings/management-keys"),
    "openmathmodel": ("OPENMATHMODEL_PLATFORM_API_KEY", "multi",
                      "Platform API key for the selected team's org_model_usage, plus "
                      "OPENMATHMODEL_TEAM_ID (a non-secret team selector)",
                      "https://openmathmodel.org/"),
    "fireworks": ("FIREWORKS_ACCOUNT_ID", "selector",
                  "Account serverless billing usage; the id selects the account and is "
                  "not a credential",
                  "https://docs.fireworks.ai/api-reference/get-billing-usage"),
    "requesty": ("REQUESTY_ADMIN_KEY", "admin",
                 "Admin Permissions (manage). No usage-only grant exists; do not make a "
                 "broad key just for monitoring",
                 "https://app.requesty.ai/api-keys"),
    "xai": ("XAI_MANAGEMENT_KEY", "admin",
            "Management Key. No usage-only grant verified; do not make one just for "
            "monitoring",
            "https://console.x.ai"),
}

# The providers whose usage endpoint needs the normal inference key, so the
# wizard does NOT ask for anything extra: asking would make a person go and
# create a key that does not exist.
NORMAL_KEY_PROVIDERS = frozenset({
    "bai", "cheaper-inference", "deepinfra", "deepseek", "hopscotch", "hyperbolic",
    "minimax", "novita", "ollama", "ollama-cloud", "opencode-console", "pollinations",
    "teamorouter", "tokenharbor", "typesafe", "venice", "vercel", "xkiro",
})


def entries() -> list[dict]:
    """The table as rows, for the wizard, the admin page and the docs."""
    return [
        {"provider": name, "variable": var, "kind": kind,
         "permission": permission, "page": page}
        for name, (var, kind, permission, page) in sorted(ADMIN_KEY_TABLE.items())
    ]


def variable_for(provider_name: str) -> str | None:
    row = ADMIN_KEY_TABLE.get(provider_name)
    return row[0] if row else None


def env_reference(provider_name: str) -> str | None:
    """The recommended ``${VAR}`` form, or None when this provider needs nothing extra."""
    var = variable_for(provider_name)
    return "${" + var + "}" if var else None


def needs_extra_key(provider_name: str) -> bool:
    """True when the provider's usage endpoint needs something beyond the key."""
    return provider_name in ADMIN_KEY_TABLE
