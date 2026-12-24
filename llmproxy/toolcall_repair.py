"""Recover, repair and validate tool calls in chat completions.

Some upstream models answer a tool-using request with their tool calls in the
wrong place or the wrong shape. The known cases:

* DeepSeek writes its native markup into the text instead of ``tool_calls``:
  the V3.2 DSML form (``<｜DSML｜function_calls>`` ... ``<｜DSML｜invoke
  name="bash">`` ... ``<｜DSML｜parameter name="command" string="true">``) and
  the older V3/V3.1 token form (``<｜tool▁calls▁begin｜>`` ...). The bars are
  the fullwidth U+FF5C and the underscores are U+2581; some gateways decode
  them to ASCII ``|`` and ``_``, so both spellings are accepted.
* Qwen and Hermes-style models write ``<tool_call>{json}</tool_call>`` (or the
  Qwen3-Coder XML body ``<function=name><parameter=k>v</parameter></function>``).
* Mistral writes ``[TOOL_CALLS][{...}]`` or ``[TOOL_CALLS]name[ARGS]{...}``.
* Llama 3 writes ``<|python_tag|>{"name": ..., "parameters": {...}}``.
* Some models answer with a fenced or bare JSON object that names a tool.
* ``function.arguments`` arrives as an object instead of a JSON string, as a
  double-encoded string, with trailing junk, or empty.

A strict client (omp, the Vercel AI SDK) then fails every call, typically with
"command must be a string (was missing)".

This module has three layers, all pure and independent of Flask:

1. **Normalizer.** ``normalize_completion`` (non-streaming) and
   ``ToolCallStreamRewriter`` (streaming) convert recognised in-text markup
   into proper ``tool_calls`` and repair argument encoding. They are strict:
   only names of tools declared in the request are accepted, ordinary prose is
   never touched, and anything that does not parse cleanly is left as it was.
   The stream rewriter holds back text only from the start of a recognised
   marker (or a possible partial marker at the end of a chunk), so plain text
   still streams promptly.
2. **Validator.** ``validate_call`` / ``validate_completion`` check each call
   against the request's JSON schema: declared name, arguments that are a JSON
   object, required properties present, top-level property types.
3. **Health.** ``ToolCallHealth`` counts invalid tool calls per upstream model
   in a sliding window, so the server can demote a model that keeps producing
   them (see ``server._note_toolcall_result``).
"""

from __future__ import annotations

import collections
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Iterable, Iterator

from .stream_normalize import _LINE_SPLIT, _split_events

logger = logging.getLogger("llmproxy.toolcall_repair")

# Held text is capped so a marker that never closes cannot grow without bound;
# past the cap the held text is released as ordinary content.
MAX_HELD_CHARS = 256 * 1024
# Upper bound on markup blocks recognized in one _scan call. Each block costs a
# slice of the remaining buffer, so the count is what bounds the total copying.
_MAX_BLOCKS_PER_SCAN = 512

# ---------------------------------------------------------------------------
# Declared tools
# ---------------------------------------------------------------------------


def declared_tools(payload) -> dict[str, dict]:
    """Map each function tool name declared in *payload* to its JSON schema.

    Accepts the OpenAI chat shape (``{"type": "function", "function": {...}}``)
    and the flat shapes used by the Responses and Anthropic dialects
    (``{"name": ..., "parameters"|"input_schema": ...}``). Tools without a
    name (built-in tools such as web search) are skipped.
    """
    out: dict[str, dict] = {}
    if not isinstance(payload, dict):
        return out
    tools = payload.get("tools")
    if not isinstance(tools, list):
        return out
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        schema = fn.get("parameters", fn.get("input_schema"))
        out[name] = schema if isinstance(schema, dict) else {}
    return out


# ---------------------------------------------------------------------------
# Argument repair
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*[ \t]*\n?(.*?)\n?```\s*$", re.S)


def _decode_object(text: str):
    """Best-effort decode of *text* into a JSON object, or ``None``.

    Tries, in order: plain JSON, a code-fenced body, a double-encoded string,
    and a leading object followed by trailing junk. Returns the dict, or None
    when none of those yields an object.
    """
    if not isinstance(text, str):
        return None
    candidates = [text.strip()]
    m = _FENCE_RE.match(text)
    if m:
        candidates.append(m.group(1).strip())
    for cand in candidates:
        if not cand:
            continue
        try:
            value = json.loads(cand)
        except (ValueError, TypeError):
            value = None
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                inner = json.loads(value)
            except (ValueError, TypeError):
                inner = None
            if isinstance(inner, dict):
                return inner
        start = cand.find("{")
        if start == 0:
            try:
                value, _end = json.JSONDecoder().raw_decode(cand)
            except (ValueError, TypeError):
                value = None
            if isinstance(value, dict):
                return value
    return None


def repair_arguments(raw) -> tuple[str, bool]:
    """Return ``(arguments_json_string, changed)`` for one tool call.

    * an object or array is serialized to a JSON string;
    * ``None`` or an empty string becomes ``"{}"`` (the validator then reports
      any missing required property);
    * a double-encoded string, a code-fenced object, or an object followed by
      trailing junk is decoded and re-serialized;
    * anything else (already valid, or not recoverable) is returned unchanged.
    """
    if raw is None:
        return "{}", True
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, ensure_ascii=False), True
    if not isinstance(raw, str):
        return json.dumps(raw, ensure_ascii=False), True
    if not raw.strip():
        return "{}", True
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        value = None
    else:
        if not isinstance(value, str):
            return raw, False
    obj = _decode_object(raw)
    if obj is None:
        return raw, False
    return json.dumps(obj, ensure_ascii=False), True


def _new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def _make_call(name: str, args) -> dict:
    if isinstance(args, str):
        arguments, _ = repair_arguments(args)
    elif args is None:
        arguments = "{}"
    else:
        arguments = json.dumps(args, ensure_ascii=False)
    return {
        "id": _new_call_id(),
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


_CALL_TYPES = frozenset({"function", "tool_use", "tool_call"})
_ARG_KEYS = ("arguments", "parameters", "args", "input")


def _call_from_obj(obj, tools: dict) -> dict | None:
    """Build a call from a JSON object that is an unambiguous call envelope, else None.

    Accepted envelopes:

    * ``{"name": N, <one argument key>: {...}}``, optionally with a string
      ``id`` and an outer ``type`` of function, tool_use or tool_call;
    * ``{"type": "function", "function": {"name": N, ...}}`` (the OpenAI call
      object), where the inner object may omit its arguments only when the
      outer ``type`` names a call; without a ``type`` the inner object must
      carry an argument key.

    Anything else, such as an object with extra keys, a non-object
    ``function``, an outer ``type`` like "record", or a bare ``{"name": N}``,
    is treated as data and left alone.
    """
    if not isinstance(obj, dict):
        return None
    if "type" in obj and (not isinstance(obj["type"], str) or obj["type"] not in _CALL_TYPES):
        # JSON Schema and other data use non-string types (lists, objects).
        return None
    if "id" in obj and not isinstance(obj["id"], str):
        return None
    if "function" in obj:
        inner = obj["function"]
        if not isinstance(inner, dict):
            return None
        if set(obj) - {"function", "type", "id", "index"}:
            return None
        if set(inner) - {"name", *_ARG_KEYS}:
            return None
        if not any(k in inner for k in _ARG_KEYS) and "type" not in obj:
            return None
    else:
        inner = obj
        if set(obj) - {"name", "type", "id", *_ARG_KEYS}:
            # An object with other keys is probably data, not a call.
            return None
        if not any(k in obj for k in _ARG_KEYS):
            return None
    name = inner.get("name")
    if not isinstance(name, str) or name not in tools:
        return None
    present = [k for k in _ARG_KEYS if k in inner]
    if len(present) > 1:
        return None
    args = inner[present[0]] if present else {}
    if args is None:
        args = {}
    if not isinstance(args, (dict, str)):
        return None
    if isinstance(args, str):
        decoded = _decode_object(args)
        if decoded is None and args.strip():
            return None
        args = decoded or {}
    return _make_call(name, args)


def _calls_from_json_value(value, tools: dict) -> list[dict] | None:
    """Calls from a decoded JSON value (one call object or a list of them)."""
    items = value if isinstance(value, list) else [value]
    if not items:
        return None
    calls = []
    for item in items:
        call = _call_from_obj(item, tools)
        if call is None:
            return None
        calls.append(call)
    return calls


# ---------------------------------------------------------------------------
# Per-family adapters
# ---------------------------------------------------------------------------
# Each parser takes the text starting AT its marker and returns one of:
#   NEED_MORE            the markup is not complete yet (streaming only)
#   FAIL                 not a valid call: leave the text as it is
#   (calls, end_index)   the calls, and where the markup ends in the text

NEED_MORE = "need_more"
FAIL = "fail"

_BAR = r"[｜|]"
_SP = r"[▁_]"

_DSML_START = re.compile(rf"<{_BAR}\s*DSML\s*{_BAR}")
_DSML_END = re.compile(rf"</{_BAR}\s*DSML\s*{_BAR}\s*function_calls\s*>")
_DSML_INVOKE = re.compile(
    rf"<{_BAR}\s*DSML\s*{_BAR}\s*invoke\s+name\s*=\s*\"([^\"]+)\"\s*>(.*?)"
    rf"</{_BAR}\s*DSML\s*{_BAR}\s*invoke\s*>",
    re.S,
)
_DSML_PARAM = re.compile(
    rf"<{_BAR}\s*DSML\s*{_BAR}\s*parameter\s+name\s*=\s*\"([^\"]+)\"((?:\s+[\w-]+\s*=\s*\"[^\"]*\")*)\s*>"
    rf"(.*?)</{_BAR}\s*DSML\s*{_BAR}\s*parameter\s*>",
    re.S,
)
_DSML_STRING_ATTR = re.compile(r"string\s*=\s*\"(true|false)\"")
# A parameter opening inside a parameter value: the previous parameter lost its
# closing tag, so the non-greedy match swallowed the next parameter.
_DSML_PARAM_OPEN = re.compile(rf"<{_BAR}\s*DSML\s*{_BAR}\s*parameter\b")

_DS_START = re.compile(rf"<{_BAR}tool{_SP}calls?{_SP}begin{_BAR}>")
_DS_END = re.compile(rf"<{_BAR}tool{_SP}calls{_SP}end{_BAR}>")
_DS_CALL = re.compile(
    rf"<{_BAR}tool{_SP}call{_SP}begin{_BAR}>(.*?)<{_BAR}tool{_SP}call{_SP}end{_BAR}>", re.S
)
_DS_SEP = re.compile(rf"<{_BAR}tool{_SP}sep{_BAR}>")
# Literal spellings of the DeepSeek call open/close markers, both bar flavours.
_DS_CALL_OPEN_TAGS = ("<｜tool▁call▁begin｜>", "<|tool_call_begin|>")
_DS_CALL_CLOSE_TAGS = ("<｜tool▁call▁end｜>", "<|tool_call_end|>")

_DSML_OPEN = re.compile(rf"<{_BAR}\s*DSML\s*{_BAR}\s*function_calls\s*>")

_QWEN_START = re.compile(r"<tool_call>")
_QWEN_END = re.compile(r"</tool_call>")
_QWEN_FN = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_QWEN_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)
# A sibling parameter opening on its own line inside a value (the previous
# parameter lost its closing tag); a value merely mentioning the tag is fine.
_QWEN_PARAM_OPEN = re.compile(r"(?:^|\n)[ \t]*<parameter=[^>\s]+>")
# Any full parameter opening inside a value, for the compact (one line) form.
_QWEN_PARAM_TAG = re.compile(r"<parameter=([^>\s]+)>")
_QWEN_QUOTES = "'\"`"

_MISTRAL_START = re.compile(r"\[TOOL_CALLS\]")
_MISTRAL_NAMED = re.compile(r"([A-Za-z0-9_.\-]+)(?:\[CALL_ID\][A-Za-z0-9_\-]+)?\[ARGS\]")

_LLAMA_START = re.compile(r"<\|python_tag\|>")
_LLAMA_STOP = re.compile(r"<\|(?:eom_id|eot_id)\|>")

# A fenced JSON block counts as a call only when it is the whole message: a
# fence that follows prose ("Example:", "Here is the config:") is an example,
# not a call, and is left alone.
_FENCE_LANGS = ("json", "tool_call", "tool_code")
_FENCE_OPEN = re.compile(r"```(?:json|tool_call|tool_code)?[ \t]*\n")
_WHOLE_FENCE = re.compile(r"\A```(?:json|tool_call|tool_code)?[ \t]*\n(.*?)\n?```\Z", re.S)
_FENCE_PARTIAL = re.compile(r"(`{1,3})([A-Za-z_]*)[ \t]*")

# Literal marker spellings used to hold back a partial marker at the end of a
# streamed chunk (e.g. a chunk that ends in "<｜DS").
_PARTIAL_MARKERS = (
    "<｜DSML｜", "<|DSML|",
    "<｜tool▁calls▁begin｜>", "<|tool_calls_begin|>", "<｜tool▁call▁begin｜>", "<|tool_call_begin|>",
    "<tool_call>", "[TOOL_CALLS]", "<|python_tag|>",
)


def _typed_value(raw: str, schema: dict, key: str, string_attr: str | None):
    """Convert a markup parameter value using the DSML hint or the schema."""
    if string_attr == "true":
        return raw
    if string_attr == "false":
        try:
            return json.loads(raw.strip())
        except (ValueError, TypeError):
            return raw
    props = schema.get("properties") if isinstance(schema, dict) else None
    prop = props.get(key) if isinstance(props, dict) else None
    ptype = prop.get("type") if isinstance(prop, dict) else None
    if ptype in (None, "string") or ptype == ["string"]:
        # Unknown or string-typed: keep the text exactly as the model wrote it.
        return raw
    try:
        return json.loads(raw.strip())
    except (ValueError, TypeError):
        return raw


def _parse_dsml(text: str, tools: dict, final: bool):
    end_m = _DSML_END.search(text)
    if end_m is None:
        if not final:
            return NEED_MORE
        region = text
    else:
        region = text[:end_m.start()]
    invokes = list(_DSML_INVOKE.finditer(region))
    if not invokes:
        return FAIL
    # Full structural coverage: between the opener, the invokes and the closer
    # there may only be whitespace. Anything else (a truncated parameter, stray
    # text) means the markup is not a clean call, so it stays text.
    opener = _DSML_OPEN.match(region)
    pos = opener.end() if opener else 0
    calls = []
    for inv in invokes:
        if region[pos:inv.start()].strip():
            return FAIL
        pos = inv.end()
        name, body = inv.group(1), inv.group(2)
        if name not in tools:
            return FAIL
        # Same guard as the Qwen parser: a parameter with no closing tag makes
        # the non-greedy finditer retry from each opening to the end of the body.
        if body.count("</parameter>") == 0 and "<parameter" in body:
            return FAIL
        params = list(_DSML_PARAM.finditer(body))
        if params:
            if _DSML_PARAM.sub("", body).strip():
                return FAIL
            if any(_DSML_PARAM_OPEN.search(p.group(3)) for p in params):
                return FAIL
            args = {}
            for p in params:
                attr = _DSML_STRING_ATTR.search(p.group(2) or "")
                args[p.group(1)] = _typed_value(
                    p.group(3), tools[name], p.group(1), attr.group(1) if attr else None
                )
        else:
            stripped = body.strip()
            args = _decode_object(stripped) if stripped else {}
            if args is None:
                return FAIL
        calls.append(_make_call(name, args))
    if end_m is not None:
        if region[pos:].strip():
            return FAIL
        return calls, end_m.end()
    # No closing function_calls tag: the markup ends with the last invoke, and
    # whatever follows it is ordinary text again.
    return calls, pos


def _parse_deepseek_tokens(text: str, tools: dict, final: bool):
    end_m = _DS_END.search(text)
    if end_m is None:
        if not final:
            return NEED_MORE
        # A call body with no closing marker makes _DS_CALL's non-greedy body
        # retry from each opening to the end of the text; reject that shape
        # first. Only the case with openings and no closer is catastrophic, and
        # that is the one a literal mention of the marker inside a JSON argument
        # cannot produce (it has the closer that belongs to its own call).
        if sum(text.count(t) for t in _DS_CALL_OPEN_TAGS) != 0 and \
                sum(text.count(t) for t in _DS_CALL_CLOSE_TAGS) == 0:
            return FAIL
        matches = list(_DS_CALL.finditer(text))
        if not matches:
            return FAIL
        last = matches[-1]
        region, end = text[:last.end()], last.end()
    else:
        region, end = text[:end_m.start()], end_m.end()
    calls = []
    for m in _DS_CALL.finditer(region):
        parts = _DS_SEP.split(m.group(1))
        if len(parts) >= 2 and parts[0].strip() == "function":
            # V3: function<sep>name\n```json\n{...}\n```
            rest = _DS_SEP.split(m.group(1), maxsplit=1)[1]
            name, _, args_text = rest.partition("\n")
        elif len(parts) >= 2:
            # V3.1: name<sep>{...}
            name, args_text = parts[0], _DS_SEP.split(m.group(1), maxsplit=1)[1]
        else:
            return FAIL
        name = name.strip()
        if name not in tools:
            return FAIL
        args = _decode_object(args_text) if args_text.strip() else {}
        if args is None:
            return FAIL
        calls.append(_make_call(name, args))
    if not calls:
        return FAIL
    return calls, end


def _qwen_sibling_names(schema, params):
    """The declared and given parameter names, built once per function call."""
    props = schema.get("properties") if isinstance(schema, dict) else None
    declared = set(props) if isinstance(props, dict) and props else None
    given = {p.group(1) for p in params}
    return declared, given


def _qwen_swallowed_sibling(value: str, declared, given) -> bool:
    """True when *value* holds the opening of a sibling parameter.

    That happens when the parameter before it lost its closing tag, so the
    non-greedy match ran on into the next parameter. An opening on its own
    line always counts. In the compact one-line form an opening counts when
    it is unquoted, names a parameter the tool declares (or the tool declares
    none, so any name could be one), and that parameter is not also given on
    its own; anything else is a literal mention of the tag inside the value.
    """
    if _QWEN_PARAM_OPEN.search(value):
        return True
    for m in _QWEN_PARAM_TAG.finditer(value):
        before = value[m.start() - 1] if m.start() else ""
        after = value[m.end()] if m.end() < len(value) else ""
        if before and before in _QWEN_QUOTES and after == before:
            continue  # quoted: a literal mention
        key = m.group(1)
        if declared is not None and key not in declared:
            continue
        if key in given:
            continue
        return True
    return False


def _parse_qwen(text: str, tools: dict, final: bool):
    start = _QWEN_START.match(text)
    if start is None:
        return FAIL
    end_m = _QWEN_END.search(text, start.end())
    if end_m is None:
        if not final:
            return NEED_MORE
        body, end = text[start.end():], len(text)
    else:
        body, end = text[start.end():end_m.start()], end_m.end()
    stripped = body.strip()
    if stripped.startswith("<function="):
        # One or more <function=...> blocks, each fully made of parameters:
        # unmatched text (a truncated parameter) leaves the whole tag as text.
        calls = []
        pos = 0
        for fn in _QWEN_FN.finditer(stripped):
            if stripped[pos:fn.start()].strip():
                return FAIL
            pos = fn.end()
            name = fn.group(1)
            if name not in tools:
                return FAIL
            inner = fn.group(2)
            # A missing closing tag makes the non-greedy regex below retry from
            # every opening and scan to the end each time (quadratic). Counting
            # the closers against the openings catches it, while a *literal*
            # mention of "<parameter=...>" inside a value still parses: the
            # closer it pairs with is the one the value's own tag opened.
            if inner.count("</parameter>") == 0 and "<parameter=" in inner:
                return FAIL
            if _QWEN_PARAM.sub("", inner).strip():
                return FAIL
            params = list(_QWEN_PARAM.finditer(inner))
            declared, given = _qwen_sibling_names(tools[name], params)
            if any(_qwen_swallowed_sibling(p.group(2), declared, given) for p in params):
                # A truncated parameter swallowed the next one: not a clean call.
                return FAIL
            args = {
                p.group(1): _typed_value(p.group(2).strip("\n"), tools[name], p.group(1), None)
                for p in _QWEN_PARAM.finditer(inner)
            }
            calls.append(_make_call(name, args))
        if not calls or stripped[pos:].strip():
            return FAIL
        return calls, end
    obj = _decode_object(stripped)
    calls = _calls_from_json_value(obj, tools) if obj is not None else None
    if calls is None:
        try:
            value = json.loads(stripped)
        except (ValueError, TypeError):
            return FAIL
        calls = _calls_from_json_value(value, tools)
    if not calls:
        return FAIL
    return calls, end


def _raw_decode_at(text: str, pos: int):
    """``(value, end)`` for the JSON value starting at *pos*, or NEED_MORE/FAIL."""
    try:
        value, end = json.JSONDecoder().raw_decode(text, pos)
    except json.JSONDecodeError:
        # Mid-stream the value may simply be incomplete; callers turn this into
        # FAIL once the text is final.
        return NEED_MORE
    return value, end


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _parse_mistral(text: str, tools: dict, final: bool):
    start = _MISTRAL_START.match(text)
    if start is None:
        return FAIL
    pos = _skip_ws(text, start.end())
    if pos >= len(text):
        return NEED_MORE if not final else FAIL
    if text[pos] in "[{":
        res = _raw_decode_at(text, pos)
        if res == NEED_MORE:
            return FAIL if final else NEED_MORE
        if res == FAIL:
            return FAIL
        value, end = res
        calls = _calls_from_json_value(value, tools)
        return (calls, end) if calls else FAIL
    named = _MISTRAL_NAMED.match(text, pos)
    if named is None:
        if not final and re.fullmatch(r"[A-Za-z0-9_.\-\[\]A-Z]*", text[pos:]):
            return NEED_MORE
        return FAIL
    name = named.group(1)
    if name not in tools:
        return FAIL
    apos = _skip_ws(text, named.end())
    if apos >= len(text):
        return NEED_MORE if not final else FAIL
    res = _raw_decode_at(text, apos)
    if res == NEED_MORE:
        return FAIL if final else NEED_MORE
    if res == FAIL or not isinstance(res[0], dict):
        return FAIL
    return [_make_call(name, res[0])], res[1]


def _parse_llama(text: str, tools: dict, final: bool):
    start = _LLAMA_START.match(text)
    if start is None:
        return FAIL
    stop = _LLAMA_STOP.search(text, start.end())
    if stop is None and not final:
        return NEED_MORE
    limit = stop.start() if stop else len(text)
    body = text[:limit]
    pos = start.end()
    calls = []
    while True:
        pos = _skip_ws(body, pos)
        if pos < len(body) and body[pos] == ";":
            pos += 1
            continue
        if pos >= len(body):
            break
        res = _raw_decode_at(body, pos)
        if res in (NEED_MORE, FAIL):
            return FAIL
        value, pos = res
        got = _calls_from_json_value(value, tools)
        if not got:
            return FAIL
        calls.extend(got)
    if not calls:
        return FAIL
    return calls, (stop.end() if stop else len(text))


_ADAPTERS = (
    ("dsml", _DSML_START, _parse_dsml),
    ("deepseek", _DS_START, _parse_deepseek_tokens),
    ("qwen", _QWEN_START, _parse_qwen),
    ("mistral", _MISTRAL_START, _parse_mistral),
    ("llama", _LLAMA_START, _parse_llama),
)


def opening_kind(text: str) -> str:
    """Classify how a message opens, for whole-message JSON recognition.

    ``"json"`` when it opens with a JSON object, a JSON array of objects, or a
    fenced JSON block (each may be a whole-message call, so a stream holds it
    to the end); ``"undecided"`` while only whitespace or a possible prefix of
    one of those has arrived; ``"other"`` otherwise. Streaming and
    non-streaming recognise the same shapes (see ``_whole_message_calls``).
    """
    s = text.lstrip()
    if not s:
        return "undecided"
    if s[0] == "{":
        return "json"
    if s[0] == "[":
        rest = s[1:].lstrip()
        if not rest:
            return "undecided"
        return "json" if rest[0] == "{" else "other"
    if s[0] == "`":
        m = _FENCE_OPEN.match(s)
        if m is not None:
            rest = s[m.end():].lstrip()
            if not rest:
                return "undecided"
            return "json" if rest[0] in "{[" else "other"
        p = _FENCE_PARTIAL.fullmatch(s)
        if p is not None:
            ticks, lang = p.group(1), p.group(2)
            if len(ticks) < 3 and not lang:
                return "undecided"
            if len(ticks) == 3 and any(full.startswith(lang) for full in _FENCE_LANGS):
                return "undecided"
        return "other"
    return "other"


def _reject_constant(name: str):
    raise ValueError(f"non-standard JSON constant {name}")


def _whole_message_calls(text: str, tools: dict):
    """``(calls, family)`` when the whole *text* is a call in JSON, else None.

    The message must be nothing but a JSON object or list of call envelopes,
    or one fenced JSON block holding them.
    """
    stripped = text.strip()
    family = "json"
    m = _WHOLE_FENCE.match(stripped)
    if m is not None:
        stripped = m.group(1).strip()
        family = "fence"
    if stripped[:1] not in ("{", "["):
        return None
    try:
        value = json.loads(stripped, parse_constant=_reject_constant)
    except (ValueError, TypeError):
        return None
    calls = _calls_from_json_value(value, tools)
    return (calls, family) if calls else None


def recovery_tools(payload, tools: dict) -> dict:
    """The declared tools that text-markup recovery may turn into calls.

    Honors the request's ``tool_choice``: ``"none"`` allows no recovery, a
    named choice (OpenAI ``{"type": "function", "function": {"name": N}}``,
    the flat Responses and Anthropic spellings ``{"type": "function"|"tool",
    "name": N}``) allows only that function, anything else allows every
    declared tool.
    """
    if not tools:
        return {}
    choice = payload.get("tool_choice") if isinstance(payload, dict) else None
    if choice == "none":
        return {}
    if isinstance(choice, dict):
        if choice.get("type") == "none":
            return {}
        name = None
        fn = choice.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
        elif choice.get("type") in ("function", "tool"):
            name = choice.get("name")
        if isinstance(name, str) and name:
            return {name: tools[name]} if name in tools else {}
    return dict(tools)


# Closing markers of the block-shaped families, used to skip a whole block
# that failed to parse.
_BLOCK_ENDS = {"dsml": _DSML_END, "deepseek": _DS_END, "qwen": _QWEN_END}


def _earliest_marker(text: str, pos: int = 0):
    best = None
    for family, regex, parser in _ADAPTERS:
        m = regex.search(text, pos)
        if m is not None and (best is None or m.start() < best[0].start()):
            best = (m, family, parser)
    return best


def _partial_marker_len(text: str) -> int:
    """Length of the longest suffix of *text* that could begin a marker."""
    best = 0
    for marker in _PARTIAL_MARKERS:
        for k in range(min(len(marker) - 1, len(text)), best, -1):
            if text.endswith(marker[:k]):
                best = k
                break
    return best


def _scan(text: str, tools: dict, final: bool) -> tuple[str, list[dict], str, list[str]]:
    """Split *text* into ``(emit, calls, held, families)``.

    ``emit`` is text safe to release now, ``calls`` the recognised calls,
    ``held`` text that may still become a call (always empty when *final*),
    and ``families`` the adapters that matched.
    """
    out: list[str] = []
    calls: list[dict] = []
    families: list[str] = []
    buf = text
    # Bound the work per call. Every iteration below slices the remaining buffer
    # (`seg = buf[m.start():]`, then `buf = seg[...]`), so an upstream that sends
    # one content string of many repeated blocks makes each block copy the rest
    # of the message: 100k blocks over 6 MB is hundreds of GB of copying. Past
    # the cap the text is released as-is rather than parsed.
    for _budget in range(_MAX_BLOCKS_PER_SCAN):
        if not buf:
            break
        found = _earliest_marker(buf)
        if found is None:
            if final:
                out.append(buf)
                return "".join(out), calls, "", families
            k = _partial_marker_len(buf)
            out.append(buf[:len(buf) - k])
            return "".join(out), calls, buf[len(buf) - k:], families
        m, family, parser = found
        out.append(buf[:m.start()])
        seg = buf[m.start():]
        try:
            res = parser(seg, tools, final)
        except Exception:  # noqa: BLE001 - a parser bug must never break a reply
            logger.warning("[toolcall_repair] %s parser error; leaving text as is", family, exc_info=True)
            res = FAIL
        if res == NEED_MORE:
            if len(seg) > MAX_HELD_CHARS:
                out.append(seg[:1])
                buf = seg[1:]
                continue
            return "".join(out), calls, seg, families
        if res == FAIL:
            # A block that failed to parse stays text as a whole: no call is
            # salvaged from inside it (an invoke of a declared tool next to one
            # that is not, say). Without a closing marker the rest is text.
            end_re = _BLOCK_ENDS.get(family)
            if end_re is not None:
                end_m = end_re.search(seg, m.end() - m.start())
                skip = end_m.end() if end_m is not None else (len(seg) if final else 0)
                if skip:
                    out.append(seg[:skip])
                    buf = seg[skip:]
                    continue
            marker_len = max(1, m.end() - m.start())
            out.append(seg[:marker_len])
            buf = seg[marker_len:]
            continue
        got, end = res
        calls.extend(got)
        families.append(family)
        buf = seg[end:]
    # Budget spent: release whatever is left as text instead of continuing to
    # re-slice it. A marker at the very end still gets its partial-marker hold
    # so a stream truncated mid-block is not emitted early.
    if buf:
        if not final:
            k = _partial_marker_len(buf)
            out.append(buf[:len(buf) - k])
            return "".join(out), calls, buf[len(buf) - k:], families
        out.append(buf)
    return "".join(out), calls, "", families


def extract_tool_calls(text: str, tools: dict) -> tuple[str, list[dict], list[str]]:
    """Recognise tool-call markup in a complete *text*.

    Returns ``(remaining_text, calls, families)``. When nothing is recognised
    the text is returned unchanged with an empty list. A whole message that is
    a bare JSON object (or list), or a single fenced JSON block, holding call
    envelopes for declared tools also counts.
    """
    if not tools or not isinstance(text, str) or not text:
        return text, [], []
    whole = _whole_message_calls(text, tools)
    if whole is not None:
        return "", whole[0], [whole[1]]
    emit, calls, _held, families = _scan(text, tools, final=True)
    if not calls:
        return text, [], []
    return emit, calls, families


# ---------------------------------------------------------------------------
# Non-streaming normalizer
# ---------------------------------------------------------------------------


def _call_signature(name, arguments) -> tuple:
    """A comparable form of one call, to spot a textual echo of a native call."""
    if not isinstance(name, str):
        # A malformed native name (a list, an object) must not make the
        # signature unhashable; validation reports it.
        name = repr(name)
    if isinstance(arguments, str):
        try:
            value = json.loads(arguments)
        except (ValueError, TypeError):
            value = arguments
    else:
        value = arguments
    try:
        canon = json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        canon = repr(value)
    return (name, canon)


def normalize_completion(data, tools: dict, recover_tools: dict | None = None) -> list[str]:
    """Repair one canonical (OpenAI) chat completion dict in place.

    Returns a list of short notes describing what changed (empty when nothing
    did). Only acts when *tools* is non-empty. *recover_tools* limits which
    tools text markup may become (see ``recovery_tools``; default: all).

    A recovered call that repeats a native call of the same message (same
    name and arguments) is a textual echo: the markup is removed and the call
    is not added twice.
    """
    notes: list[str] = []
    if not tools or not isinstance(data, dict):
        return notes
    recover = tools if recover_tools is None else recover_tools
    choices = data.get("choices")
    if not isinstance(choices, list):
        return notes
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        existing = msg.get("tool_calls")
        native_sigs = set()
        if isinstance(existing, list):
            for call in existing:
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict):
                    continue
                fixed, changed = repair_arguments(fn.get("arguments"))
                if changed:
                    fn["arguments"] = fixed
                    notes.append("arguments_repaired")
                if not call.get("id"):
                    call["id"] = _new_call_id()
                    notes.append("id_filled")
                if not call.get("type"):
                    call["type"] = "function"
                    notes.append("type_filled")
                native_sigs.add(_call_signature(fn.get("name"), fn.get("arguments")))
        content = msg.get("content")
        if recover and isinstance(content, str) and content:
            remaining, calls, families = extract_tool_calls(content, recover)
            if calls:
                fresh = [
                    c for c in calls
                    if _call_signature(c["function"]["name"], c["function"]["arguments"])
                    not in native_sigs
                ]
                if len(fresh) < len(calls):
                    notes.append("markup_duplicate_dropped")
                if fresh:
                    msg["tool_calls"] = (existing if isinstance(existing, list) else []) + fresh
                # Signal by the calls that survive, including a native call
                # whose textual echo was dropped.
                if msg.get("tool_calls") and choice.get("finish_reason") in (None, "stop"):
                    choice["finish_reason"] = "tool_calls"
                msg["content"] = remaining.strip() or None
                notes.extend(f"markup:{f}" for f in families)
    return notes


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

_JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


def validate_call(name, arguments, tools: dict) -> str | None:
    """Return a short problem description for one call, or None when valid."""
    if not isinstance(name, str) or not name:
        return "tool call has no function name"
    if name not in tools:
        return f"tool '{name}' was not declared in the request"
    if isinstance(arguments, dict):
        args = arguments
        try:
            json.dumps(args, allow_nan=False)
        except (ValueError, TypeError):
            return f"{name}: arguments are not valid JSON"
    else:
        if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
            # Absent arguments mean "no arguments".
            args = {}
        elif not isinstance(arguments, str):
            # A raw array, number or Boolean is malformed, not absent.
            return f"{name}: arguments are not a JSON object"
        else:
            try:
                # Strict JSON: NaN, Infinity and -Infinity are not JSON and a
                # strict client rejects them.
                args = json.loads(arguments, parse_constant=_reject_constant)
            except (ValueError, TypeError):
                return f"{name}: arguments are not valid JSON"
    if not isinstance(args, dict):
        return f"{name}: arguments are not a JSON object"
    schema = tools.get(name) or {}
    required = schema.get("required") if isinstance(schema, dict) else None
    if isinstance(required, list):
        for key in required:
            if isinstance(key, str) and key not in args:
                return f"{name}: missing required argument '{key}'"
    props = schema.get("properties") if isinstance(schema, dict) else None
    if isinstance(props, dict):
        for key, value in args.items():
            prop = props.get(key)
            if not isinstance(prop, dict):
                continue
            ptype = prop.get("type")
            types = ptype if isinstance(ptype, list) else [ptype] if isinstance(ptype, str) else []
            checks = [_JSON_TYPES[t] for t in types if t in _JSON_TYPES]
            if checks and not any(check(value) for check in checks):
                return f"{name}: argument '{key}' must be {'/'.join(types)}"
    return None


def validate_completion(data, tools: dict) -> list[str]:
    """Problems with every tool call in a canonical chat completion dict."""
    problems: list[str] = []
    if not tools or not isinstance(data, dict):
        return problems
    for choice in data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                problems.append("tool call is not an object")
                continue
            fn = call.get("function")
            if not isinstance(fn, dict):
                problems.append("tool call has no function object")
                continue
            problem = validate_call(fn.get("name"), fn.get("arguments"), tools)
            if problem:
                problems.append(problem)
    return problems


# ---------------------------------------------------------------------------
# Streaming rewriter
# ---------------------------------------------------------------------------


class _ChoiceState:
    __slots__ = ("held", "started", "bare", "native", "native_slots", "slot_map", "next_index",
                 "synthesized", "pending", "consolidated", "bad", "deduped")

    def __init__(self) -> None:
        self.held = ""
        self.started = False
        self.bare = False
        # wire tool-call index -> [name, arguments text], native and emitted synthesized calls
        self.native: dict[int, list] = {}
        # the wire indexes that belong to native (upstream) calls
        self.native_slots: set[int] = set()
        # upstream tool-call index -> wire index
        self.slot_map: dict[int, int] = {}
        self.next_index = 0
        self.synthesized = False
        # calls recovered from text, emitted when the choice finishes
        self.pending: list[dict] = []
        self.consolidated = False
        # structural problems seen in native deltas (a non-object function)
        self.bad: list[str] = []
        # a recovered call was dropped as an echo of a native call
        self.deduped = False


class ToolCallStreamRewriter:
    """Rewrite canonical OpenAI ``chat.completion.chunk`` dicts on the fly.

    ``feed(chunk)`` returns ``(chunks_out, changed)``. Text is released as soon
    as it cannot be the start of a recognised marker; from a marker onward it
    is held until the markup is complete, then removed (or released unchanged
    if it does not parse). The calls recovered from markup are emitted as
    ``tool_calls`` deltas when the choice finishes (its ``finish_reason``, the
    ``[DONE]`` sentinel ``None``, or ``close()``), after every native call of
    the choice is known. That lets the rewriter:

    * drop a recovered call that merely echoes a native call (same name and
      arguments), and
    * give recovered calls wire indexes after the native ones, so no index is
      ever used for two different calls (a native index that would collide is
      remapped).

    Options:

    * ``recover_tools``: the tools markup may become (see ``recovery_tools``);
      default every declared tool.
    * ``repair=False``: validate only. Nothing is rewritten: no markup
      recovery, no argument re-encoding, no index remapping.
    * ``consolidate_native=True``: for a stream that is already fully
      buffered. Native argument fragments are withheld and each native call's
      arguments are sent once, repaired (``repair_arguments``), just before the
      finish. Use it only when ``native_needs_repair()`` said so on a first
      pass, so a sound stream keeps its original bytes.

    ``calls()`` returns every tool call the stream carried, native and
    synthesized, as ``(name, arguments)`` pairs, and ``problems()`` validates
    them against the declared tools.
    """

    def __init__(self, tools: dict, *, recover_tools: dict | None = None, repair: bool = True,
                 consolidate_native: bool = False) -> None:
        self.tools = tools or {}
        self.repair = bool(repair)
        if not self.repair:
            self.recover: dict = {}
        else:
            self.recover = self.tools if recover_tools is None else (recover_tools or {})
        self.consolidate = bool(consolidate_native) and self.repair
        self._choices: dict[int, _ChoiceState] = {}
        self._template: dict = {}
        self._closed = False
        self.families: list[str] = []
        self.duplicates_dropped = 0

    # -- helpers --
    def _state(self, index: int) -> _ChoiceState:
        st = self._choices.get(index)
        if st is None:
            st = self._choices[index] = _ChoiceState()
        return st

    def _chunk(self, index: int, delta: dict, finish=None) -> dict:
        out = {k: v for k, v in self._template.items()}
        out["object"] = "chat.completion.chunk"
        out["choices"] = [{"index": index, "delta": delta, "finish_reason": finish}]
        return out

    def _push(self, st: _ChoiceState, text: str, final: bool) -> tuple[str, list[dict]]:
        if not self.recover:
            return text, []
        buf = st.held + text
        st.held = ""
        if not buf:
            return "", []
        if not st.started:
            kind = opening_kind(buf)
            if kind == "undecided":
                if not buf.strip():
                    return buf, []
                if not final:
                    st.held = buf
                    return "", []
                kind = "other"
            st.started = True
            st.bare = kind == "json"
        if st.bare:
            if not final:
                if len(buf) <= MAX_HELD_CHARS:
                    st.held = buf
                    return "", []
                st.bare = False
            else:
                try:
                    remaining, calls, families = extract_tool_calls(buf, self.recover)
                except Exception:  # noqa: BLE001 - a parser bug must not lose held text
                    logger.warning("[toolcall_repair] parser error; releasing held text", exc_info=True)
                    return buf, []
                if calls:
                    self.families.extend(families)
                    return remaining, calls
                return buf, []
        try:
            emit, calls, held, families = _scan(buf, self.recover, final)
        except Exception:  # noqa: BLE001 - a parser bug must not lose held text
            logger.warning("[toolcall_repair] parser error; releasing held text", exc_info=True)
            st.bare = False
            return buf, []
        self.families.extend(families)
        st.held = held
        return emit, calls

    def _free_slot(self, st: _ChoiceState, wanted: int | None = None) -> int:
        slot = wanted if wanted is not None and wanted not in st.native else st.next_index
        while slot in st.native:
            slot += 1
        st.next_index = max(st.next_index, slot + 1)
        return slot

    def _native_delta(self, st: _ChoiceState, tc: dict) -> bool:
        """Track one native tool-call delta; True when it was rewritten."""
        changed = False
        up = tc.get("index") if isinstance(tc.get("index"), int) else 0
        wire = st.slot_map.get(up)
        if wire is None:
            wire = self._free_slot(st, up)
            st.slot_map[up] = wire
            st.native[wire] = ["", ""]
            st.native_slots.add(wire)
        if wire != up and self.repair:
            tc["index"] = wire
            changed = True
        entry = st.native[wire]
        fn = tc.get("function")
        if fn is None:
            return changed
        if not isinstance(fn, dict):
            st.bad.append("tool call has no function object")
            return changed
        if isinstance(fn.get("name"), str) and fn["name"]:
            entry[0] = fn["name"]
        args = fn.get("arguments")
        if isinstance(args, str):
            entry[1] += args
            if self.consolidate and args:
                fn["arguments"] = ""
                changed = True
        elif args is not None:
            # An object where the wire format wants a JSON string: serialize it
            # in place so the client receives a string too.
            text = json.dumps(args, ensure_ascii=False)
            entry[1] += text
            if self.repair:
                fn["arguments"] = "" if self.consolidate else text
                changed = True
        return changed

    def _finish_calls(self, index: int, st: _ChoiceState) -> list[dict]:
        out: list[dict] = []
        if self.consolidate and not st.consolidated:
            st.consolidated = True
            for wire in sorted(st.native_slots):
                fixed, _ = repair_arguments(st.native[wire][1])
                st.native[wire][1] = fixed
                out.append(self._chunk(
                    index, {"tool_calls": [{"index": wire, "function": {"arguments": fixed}}]}
                ))
        if st.pending:
            native_sigs = {
                _call_signature(st.native[w][0], repair_arguments(st.native[w][1])[0])
                for w in st.native_slots
            }
            for call in st.pending:
                fn = call["function"]
                if _call_signature(fn["name"], fn["arguments"]) in native_sigs:
                    self.duplicates_dropped += 1
                    st.deduped = True
                    continue
                slot = self._free_slot(st)
                st.native[slot] = [fn["name"], fn["arguments"]]
                st.synthesized = True
                out.append(self._chunk(index, {"tool_calls": [{"index": slot, **call}]}))
            st.pending = []
        return out

    def _flush_all(self) -> list[dict]:
        out = []
        for index, st in sorted(self._choices.items()):
            emit, calls = self._push(st, "", final=True)
            st.pending.extend(calls)
            if emit:
                out.append(self._chunk(index, {"content": emit}))
            out.extend(self._finish_calls(index, st))
        return out

    # -- public --
    def feed(self, chunk) -> tuple[list, bool]:
        if chunk is None:
            flushed = self._flush_all()
            self._closed = True
            return flushed + [None], bool(flushed)
        if not isinstance(chunk, dict) or not isinstance(chunk.get("choices"), list):
            return [chunk], False
        for key in ("id", "model", "created", "system_fingerprint"):
            if key in chunk:
                self._template[key] = chunk[key]
        changed = False
        extra: list[dict] = []
        for choice in chunk["choices"]:
            if not isinstance(choice, dict):
                continue
            index = choice.get("index") if isinstance(choice.get("index"), int) else 0
            st = self._state(index)
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        st.bad.append("tool call is not an object")
                        continue
                    if self._native_delta(st, tc):
                        changed = True
                content = delta.get("content")
                if isinstance(content, str) and content:
                    emit, calls = self._push(st, content, final=False)
                    st.pending.extend(calls)
                    if emit != content:
                        changed = True
                        if emit:
                            delta["content"] = emit
                        else:
                            delta.pop("content", None)
            finish = choice.get("finish_reason")
            if finish:
                emit, calls = self._push(st, "", final=True)
                st.pending.extend(calls)
                tail = []
                if emit:
                    tail.append(self._chunk(index, {"content": emit}))
                tail.extend(self._finish_calls(index, st))
                if tail:
                    changed = True
                    choice["finish_reason"] = None
                    calls_signalled = st.synthesized or st.deduped
                    final_finish = "tool_calls" if calls_signalled and finish == "stop" else finish
                    tail.append(self._chunk(index, {}, final_finish))
                    extra.extend(tail)
                elif (st.synthesized or st.deduped) and finish == "stop":
                    choice["finish_reason"] = "tool_calls"
                    changed = True
        out: list = []
        main_has_payload = bool(chunk.get("usage")) or any(
            isinstance(c, dict) and (
                c.get("finish_reason")
                or (isinstance(c.get("delta"), dict) and any(v not in (None, "", [], {}) for v in c["delta"].values()))
                or c.get("logprobs")
            )
            for c in chunk["choices"]
        ) or not chunk["choices"]
        if main_has_payload or not changed:
            out.append(chunk)
        out.extend(extra)
        return out, changed

    def close(self) -> list[dict]:
        """Flush held text at the end of a stream that sent no ``[DONE]``."""
        if self._closed:
            return []
        self._closed = True
        return self._flush_all()

    def calls(self, repaired: bool = False) -> list[tuple[str, str]]:
        """Every call as ``(name, arguments)``; *repaired* applies ``repair_arguments``.

        Pass ``repaired=True`` for a fully buffered stream that will be sent
        consolidated (see ``consolidate_native``), so validation sees what the
        client will receive.
        """
        out = []
        for _index, st in sorted(self._choices.items()):
            for _slot, (name, args) in sorted(st.native.items()):
                out.append((name, repair_arguments(args)[0] if repaired else args))
        return out

    def native_needs_repair(self) -> bool:
        """True when some native call's arguments would change under ``repair_arguments``."""
        return any(
            repair_arguments(st.native[w][1])[1]
            for st in self._choices.values() for w in st.native_slots
        )

    def problems(self, repaired: bool = False) -> list[str]:
        out = []
        for _index, st in sorted(self._choices.items()):
            out.extend(st.bad)
        for name, args in self.calls(repaired):
            problem = validate_call(name, args, self.tools)
            if problem:
                out.append(problem)
        return out


def rewrite_canonical_stream(chunks: Iterable, rewriter: ToolCallStreamRewriter) -> Iterator:
    """Run canonical chunk dicts (``None`` for ``[DONE]``) through *rewriter*."""
    for chunk in chunks:
        out, _changed = rewriter.feed(chunk)
        yield from out
    yield from rewriter.close()


def _sse(obj) -> bytes:
    if obj is None:
        return b"data: [DONE]\n\n"
    return ("data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n\n").encode(
        "utf-8", errors="backslashreplace"
    )


def _rewrite_event(raw: bytes, rewriter: ToolCallStreamRewriter) -> Iterator[bytes]:
    text = raw.decode("utf-8", "replace")
    lines = _LINE_SPLIT.split(text)
    data_lines = [ln for ln in lines if ln.startswith("data:")]
    if not data_lines:
        yield raw
        return
    data = "\n".join(ln[len("data:"):].lstrip(" ") for ln in data_lines)
    if data.strip() == "[DONE]":
        out, _changed = rewriter.feed(None)
        for obj in out[:-1]:
            yield _sse(obj)
        yield raw
        return
    try:
        parsed = json.loads(data)
    except (ValueError, TypeError):
        yield raw
        return
    try:
        out, changed = rewriter.feed(parsed)
    except Exception:  # noqa: BLE001 - never let a repair bug kill a stream
        logger.warning("[toolcall_repair] rewriter error; relaying event unchanged", exc_info=True)
        yield raw
        return
    if not changed:
        yield raw
        return
    for obj in out:
        yield _sse(obj)


def rewrite_sse_stream(byte_iter: Iterable[bytes], rewriter: ToolCallStreamRewriter) -> Iterator[bytes]:
    """Reframe an OpenAI chat SSE byte stream and rewrite tool-call markup.

    Events the rewriter leaves alone are relayed as their original bytes.
    """
    buf = bytearray()
    for chunk in byte_iter:
        if not chunk:
            continue
        buf += chunk
        for event in _split_events(buf):
            yield from _rewrite_event(event, rewriter)
    if buf.strip():
        yield from _rewrite_event(bytes(buf), rewriter)
    for obj in rewriter.close():
        yield _sse(obj)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class ToolCallHealth:
    """Sliding-window count of invalid tool calls per upstream model.

    ``note_invalid(key, threshold, window_s)`` records one failure and returns
    True when *key* has now reached *threshold* failures inside the window (the
    window is then cleared, so the caller demotes once per burst). A valid
    call does not erase earlier failures: the point is to catch a model that
    fails intermittently. Per process; the demotion itself goes through the
    shared saturation registry, so every worker sees it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fails: dict[str, collections.deque] = {}

    def note_invalid(self, key: str, threshold: int, window_s: float, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            dq = self._fails.setdefault(key, collections.deque())
            dq.append(now)
            while dq and now - dq[0] > window_s:
                dq.popleft()
            if len(dq) >= max(1, threshold):
                dq.clear()
                return True
            return False

    def count(self, key: str, window_s: float, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        with self._lock:
            dq = self._fails.get(key)
            if not dq:
                return 0
            return sum(1 for t in dq if now - t <= window_s)

    def reset(self) -> None:
        with self._lock:
            self._fails.clear()
