"""Anthropic Messages dialect — inbound and outbound.

* **Inbound** powers the ``/v1/messages`` route: an Anthropic Messages request
  is converted to the canonical OpenAI schema (so all existing routing, virtual
  models, and usage accounting apply unchanged), and the canonical response is
  rendered back into the Anthropic shape — including the Anthropic streaming
  event format.
* **Outbound** lets a provider with ``"protocol": "anthropic"`` be reached over
  its native ``/messages`` endpoint (``x-api-key`` + ``anthropic-version``),
  translating the canonical OpenAI request/response/stream to/from Messages.

Covers text, tool definitions + tool calls + tool results, and token usage.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator

from ..config import provider_api_key
from .base import (
    InboundAdapter,
    OutboundAdapter,
    iter_sse_events,
    register_inbound,
    register_outbound,
    sse_event,
)

ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_MAX_TOKENS = 4096

_FINISH_TO_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
    None: "end_turn",
}
_STOP_TO_FINISH = {
    "end_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "stop_sequence": "stop",
    "refusal": "stop",
    None: "stop",
}


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text", ""))
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    return "" if content is None else str(content)


def _system_text(system) -> str:
    """Anthropic ``system`` may be a string or a list of text blocks."""
    if isinstance(system, list):
        return "".join(
            b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text"
        )
    return system or ""


# ---------------------------------------------------------------------------
# Prompt-cache breakpoints (``cache_control``)
# ---------------------------------------------------------------------------
# Anthropic marks a cacheable prefix by hanging ``cache_control`` off the last
# block it should cover. Flattening blocks to a bare string — which every path
# here used to do — silently deleted those markers, so a client that had
# carefully placed its breakpoints got no caching and no warning, only a bigger
# bill and a slower turn.
#
# The canonical middle is OpenAI chat, which has somewhere to put this: content
# as a list of parts, with the marker riding on the part. That is the same shape
# OpenRouter uses, so it also survives to an OpenAI-protocol upstream unchanged.
# Structure is only introduced when a marker is actually present, so the common
# uncached request still flattens to a plain string exactly as before.

def _has_cache_control(blocks) -> bool:
    """True when any block in *blocks* carries a ``cache_control`` marker."""
    if not isinstance(blocks, list):
        return False
    return any(isinstance(b, dict) and b.get("cache_control") for b in blocks)


def _text_parts_with_cache_control(blocks) -> list[dict]:
    """Anthropic text blocks -> canonical content parts, markers preserved."""
    parts: list[dict] = []
    for b in blocks:
        if not isinstance(b, dict) or b.get("type") != "text":
            continue
        part: dict = {"type": "text", "text": b.get("text", "")}
        if b.get("cache_control"):
            part["cache_control"] = b["cache_control"]
        parts.append(part)
    return parts


def _system_content(system):
    """Canonical ``system`` content: a string, or parts when cached.

    Returns the flattened string for the ordinary case and a parts list only
    when the client placed a cache breakpoint, so an uncached request produces
    exactly the message it always did.
    """
    if isinstance(system, list) and _has_cache_control(system):
        return _text_parts_with_cache_control(system)
    return _system_text(system)


# ---------------------------------------------------------------------------
# canonical OpenAI  ->  Anthropic Messages (request body)
# ---------------------------------------------------------------------------

def _canonical_text_blocks(content) -> list[dict]:
    """Canonical content -> Anthropic text blocks, ``cache_control`` preserved.

    A plain string yields a single unmarked block, which is what this path has
    always produced. A parts list yields one block per part and carries any
    breakpoint across, so a cache marker that arrived on an inbound Anthropic
    request survives the round trip back out to an Anthropic upstream.
    """
    if isinstance(content, list):
        blocks: list[dict] = []
        for part in content:
            if isinstance(part, str):
                blocks.append({"type": "text", "text": part})
                continue
            if not isinstance(part, dict):
                continue
            block: dict = {"type": "text", "text": part.get("text", "")}
            if part.get("cache_control"):
                block["cache_control"] = part["cache_control"]
            blocks.append(block)
        return blocks
    text = _text_of(content)
    return [{"type": "text", "text": text}] if text else []


def _last_marker(content):
    """The ``cache_control`` on the last marked part of *content*, if any."""
    if not isinstance(content, list):
        return None
    for part in reversed(content):
        if isinstance(part, dict) and part.get("cache_control"):
            return part["cache_control"]
    return None


def _openai_to_anthropic_messages(messages: list[dict]) -> tuple[list, list[dict]]:
    system_chunks: list[str] = []
    system_blocks: list[dict] = []
    out: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            content = msg.get("content")
            if isinstance(content, list):
                system_blocks.extend(_canonical_text_blocks(content))
            else:
                system_chunks.append(_text_of(content))
            continue
        if role == "tool":
            result: dict = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": _text_of(msg.get("content")),
            }
            marker = _last_marker(msg.get("content"))
            if marker:
                result["cache_control"] = marker
            # Anthropic requires roles to alternate, and one assistant turn with
            # N tool calls is answered by N tool messages: folding them into one
            # user turn keeps assistant,user,user from being rejected.
            if out and out[-1].get("role") == "user" and isinstance(out[-1].get("content"), list):
                out[-1]["content"].append(result)
            else:
                out.append({"role": "user", "content": [result]})
            continue
        if role == "assistant":
            blocks: list[dict] = _canonical_text_blocks(msg.get("content"))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (ValueError, TypeError):
                    args = {}
                blocks.append({"type": "tool_use", "id": tc.get("id", ""),
                               "name": fn.get("name"), "input": args})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            continue
        # user (and any other role) -> user text block
        user_blocks = _canonical_text_blocks(msg.get("content"))
        out.append({"role": "user", "content": user_blocks or [{"type": "text", "text": ""}]})
    # A marked system prompt has to stay a block list for its breakpoint to mean
    # anything; an unmarked one collapses to the plain string as before.
    if system_blocks:
        joined = "\n".join(c for c in system_chunks if c)
        if joined:
            system_blocks.insert(0, {"type": "text", "text": joined})
        return system_blocks, out
    return "\n".join(c for c in system_chunks if c), out


def _to_anthropic_request(payload: dict) -> dict:
    system, messages = _openai_to_anthropic_messages(payload.get("messages", []))
    body: dict = {
        "model": payload.get("model", ""),
        "max_tokens": payload.get("max_tokens") or payload.get("max_completion_tokens")
        or _DEFAULT_MAX_TOKENS,
        "messages": messages,
    }
    if system:
        body["system"] = system
    if payload.get("temperature") is not None:
        body["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        body["top_p"] = payload["top_p"]
    if payload.get("stop") is not None:
        stop = payload["stop"]
        body["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    if payload.get("stream"):
        body["stream"] = True
    # Top-level ``cache_control`` is Anthropic's automatic caching: one
    # breakpoint that the API places on the last cacheable block itself.
    if isinstance(payload.get("cache_control"), dict):
        body["cache_control"] = payload["cache_control"]
    tools = []
    for tool in payload.get("tools") or []:
        if tool.get("type") == "function" and tool.get("function"):
            fn = tool["function"]
            entry: dict = {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
            if tool.get("cache_control"):
                entry["cache_control"] = tool["cache_control"]
            tools.append(entry)
    if tools:
        body["tools"] = tools
        # Anthropic defaults to "auto"; a required tool or an explicit function
        # would be silently ignored without translating the caller's choice.
        choice = payload.get("tool_choice")
        if choice == "required":
            body["tool_choice"] = {"type": "any"}
        elif choice == "none":
            body["tool_choice"] = {"type": "none"}
        elif choice == "auto":
            body["tool_choice"] = {"type": "auto"}
        elif isinstance(choice, dict):
            fn = choice.get("function") or {}
            if fn.get("name"):
                body["tool_choice"] = {"type": "tool", "name": fn["name"]}
    return body


# ---------------------------------------------------------------------------
# Anthropic Messages (response)  <->  canonical OpenAI (response)
# ---------------------------------------------------------------------------

# Anthropic reports cache activity as two extra usage counters. OpenAI carries
# the read side as ``prompt_tokens_details.cached_tokens``; there is no standard
# OpenAI field for the write side, so it is surfaced under its Anthropic name.
# Without this a caller has no way to tell a cache hit from a miss, which makes
# a caching setup impossible to verify — the one number you actually want.

def _cache_usage_fields(usage_in: dict) -> dict:
    """Canonical usage extras describing prompt-cache activity, if any."""
    out: dict = {}
    read = usage_in.get("cache_read_input_tokens")
    written = usage_in.get("cache_creation_input_tokens")
    if isinstance(read, int) or isinstance(written, int):
        details: dict = {"cached_tokens": read if isinstance(read, int) else 0}
        if isinstance(written, int):
            # OpenRouter's name for the write side, so one reader serves both.
            details["cache_write_tokens"] = written
        out["prompt_tokens_details"] = details
    if isinstance(read, int):
        out["cache_read_input_tokens"] = read
    if isinstance(written, int):
        out["cache_creation_input_tokens"] = written
    if isinstance(usage_in.get("cache_creation"), dict):
        out["cache_creation"] = usage_in["cache_creation"]
    return out


def _prompt_tokens(usage_in: dict) -> int:
    """All input tokens, cached or not, as OpenAI counts ``prompt_tokens``.

    Anthropic's ``input_tokens`` counts only what came after the last cache
    breakpoint; the cached and newly written prefix are reported separately.
    OpenAI's ``prompt_tokens`` includes its cached tokens, so the canonical
    figure is the sum, and ``cached_tokens`` stays a subset of it.
    """
    total = 0
    for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        value = usage_in.get(key)
        if isinstance(value, int):
            total += value
    return total


def _anthropic_usage_from_canonical(usage: dict) -> dict:
    """Canonical usage -> Anthropic counters (``input_tokens`` excludes cache)."""
    details = usage.get("prompt_tokens_details") or {}
    read = usage.get("cache_read_input_tokens")
    if not isinstance(read, int):
        read = details.get("cached_tokens") if isinstance(details.get("cached_tokens"), int) else 0
    written = usage.get("cache_creation_input_tokens")
    if not isinstance(written, int):
        written = (details.get("cache_write_tokens")
                   if isinstance(details.get("cache_write_tokens"), int) else 0)
    prompt = usage.get("prompt_tokens", 0) or 0
    out: dict = {"input_tokens": max(prompt - read - written, 0)}
    if read or written or "prompt_tokens_details" in usage:
        out["cache_read_input_tokens"] = read
        out["cache_creation_input_tokens"] = written
    if isinstance(usage.get("cache_creation"), dict):
        out["cache_creation"] = usage["cache_creation"]
    return out


def _anthropic_response_to_openai(data: dict) -> dict:
    text_out = []
    tool_calls = []
    for block in data.get("content") or []:
        if block.get("type") == "text":
            text_out.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append({
                "id": block.get("id", ""),
                "type": "function",
                "function": {
                    "name": block.get("name"),
                    "arguments": json.dumps(block.get("input", {}), separators=(",", ":")),
                },
            })
    message: dict = {"role": "assistant", "content": "".join(text_out) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    finish = _STOP_TO_FINISH.get(data.get("stop_reason"), "stop")
    usage_in = data.get("usage") or {}
    out = {
        "id": data.get("id", "chatcmpl-anthropic"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": data.get("model", ""),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            **_cache_usage_fields(usage_in),
            "prompt_tokens": _prompt_tokens(usage_in),
            "completion_tokens": usage_in.get("output_tokens", 0),
            "total_tokens": _prompt_tokens(usage_in) + usage_in.get("output_tokens", 0),
        },
    }
    return out


def _openai_response_to_anthropic(data: dict) -> dict:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message", {})
    content_blocks: list[dict] = []
    text = message.get("content")
    if text:
        content_blocks.append({"type": "text", "text": text})
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            inp = json.loads(fn.get("arguments") or "{}")
        except (ValueError, TypeError):
            inp = {}
        content_blocks.append({"type": "tool_use", "id": tc.get("id", ""),
                               "name": fn.get("name"), "input": inp})
    usage = data.get("usage") or {}
    return {
        "id": data.get("id", "msg_proxy"),
        "type": "message",
        "role": "assistant",
        "model": data.get("model", ""),
        "content": content_blocks,
        "stop_reason": _FINISH_TO_STOP.get(choice.get("finish_reason"), "end_turn"),
        "stop_sequence": None,
        "usage": {
            **_anthropic_usage_from_canonical(usage),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ---------------------------------------------------------------------------
# Anthropic Messages (request)  ->  canonical OpenAI (request)   [inbound]
# ---------------------------------------------------------------------------

def _anthropic_to_openai_request(body: dict) -> dict:
    messages: list[dict] = []
    system = _system_content(body.get("system"))
    if system:
        messages.append({"role": "system", "content": system})
    for msg in body.get("messages", []):
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        tool_results: list[dict] = []
        cached = _has_cache_control(content)
        for block in content or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input", {}), separators=(",", ":")),
                    },
                })
            elif btype == "tool_result":
                result_text = _text_of(block.get("content"))
                marker = block.get("cache_control") or (
                    _last_marker(block.get("content")))
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    # A marked result keeps its breakpoint as a content part.
                    "content": ([{"type": "text", "text": result_text, "cache_control": marker}]
                                if marker else result_text),
                })
        # Only build a parts list when a cache breakpoint is actually present;
        # otherwise flatten to the plain string this has always produced.
        text_content = (
            _text_parts_with_cache_control(content) if cached else "".join(text_parts)
        )
        if role == "assistant":
            m: dict = {"role": "assistant", "content": text_content or None}
            if tool_calls:
                m["tool_calls"] = tool_calls
            messages.append(m)
        else:  # user
            if text_parts:
                messages.append({"role": "user", "content": text_content})
            messages.extend(tool_results)

    payload: dict = {"model": body.get("model", ""), "messages": messages}
    if isinstance(body.get("cache_control"), dict):
        payload["cache_control"] = body["cache_control"]
    if body.get("max_tokens") is not None:
        payload["max_tokens"] = body["max_tokens"]
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        payload["stop"] = body["stop_sequences"]
    if body.get("stream"):
        payload["stream"] = True
    tools = []
    for tool in body.get("tools") or []:
        entry: dict = {"type": "function", "function": {
            "name": tool.get("name"),
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
        }}
        # A breakpoint on a tool definition caches the whole tool block; carry it
        # on the canonical entry so an Anthropic upstream gets it back.
        if tool.get("cache_control"):
            entry["cache_control"] = tool["cache_control"]
        tools.append(entry)
    if tools:
        payload["tools"] = tools
        if isinstance(body.get("tool_choice"), dict):
            tc = body["tool_choice"]
            if tc.get("type") == "tool" and tc.get("name"):
                payload["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
            elif tc.get("type") in ("any", "auto"):
                payload["tool_choice"] = "required" if tc["type"] == "any" else "auto"
            elif tc.get("type") == "none":
                # Tools are declared but must not be called: keep that, so the
                # proxy never turns text into a call for this request.
                payload["tool_choice"] = "none"
    return payload


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------

class AnthropicOutbound(OutboundAdapter):
    name = "anthropic"

    def build_request(self, endpoint, base_url, provider_cfg, payload, *, stream, forwarded_headers):
        url = f"{base_url}/messages"
        headers = {"Content-Type": "application/json", "anthropic-version": ANTHROPIC_VERSION}
        api_key = provider_api_key(provider_cfg)
        if api_key:
            headers["x-api-key"] = api_key
        # Only the User-Agent is taken from the forwarded set. This adapter
        # deliberately ignores the rest (attribution headers aimed at
        # OpenAI-compatible gateways mean nothing here), but identifying
        # ourselves is not attribution -- without it this path sends whatever
        # the HTTP library defaults to, which is what got a caller a CDN block
        # page instead of an answer. See _outbound_user_agent in server.py.
        user_agent = (forwarded_headers or {}).get("User-Agent")
        if user_agent:
            headers["User-Agent"] = user_agent
        # A client's beta opt-ins are Anthropic's own feature switches, so they
        # are the one other header that does mean something here.
        beta = (forwarded_headers or {}).get("anthropic-beta")
        if beta:
            headers["anthropic-beta"] = beta
        return url, headers, _to_anthropic_request(payload)

    def translate_response(self, content: bytes) -> bytes:
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            return content
        if data.get("type") == "error":
            return content  # leave upstream error bodies intact
        return json.dumps(_anthropic_response_to_openai(data)).encode("utf-8")

    def parse_stream(self, byte_iter: Iterable[bytes]) -> Iterator[dict | None]:
        model = ""
        finish = None
        usage: dict = {}
        block_tool: dict[int, int] = {}      # anthropic block index -> openai tool index
        next_tool = 0
        for event, data in iter_sse_events(byte_iter):
            try:
                obj = json.loads(data)
            except (ValueError, TypeError):
                continue
            etype = event or obj.get("type")
            if etype == "message_start":
                msg = obj.get("message", {})
                model = msg.get("model", "")
                usage.update(msg.get("usage") or {})
                yield {"object": "chat.completion.chunk", "model": model,
                       "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
            elif etype == "content_block_start":
                block = obj.get("content_block", {})
                if block.get("type") == "tool_use":
                    idx = obj.get("index", 0)
                    oai_i = next_tool
                    block_tool[idx] = oai_i
                    next_tool += 1
                    yield {"object": "chat.completion.chunk", "model": model, "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": [{"index": oai_i, "id": block.get("id", ""),
                                                  "type": "function",
                                                  "function": {"name": block.get("name"), "arguments": ""}}]},
                        "finish_reason": None}]}
            elif etype == "content_block_delta":
                delta = obj.get("delta", {})
                if delta.get("type") == "text_delta":
                    yield {"object": "chat.completion.chunk", "model": model, "choices": [{
                        "index": 0, "delta": {"content": delta.get("text", "")}, "finish_reason": None}]}
                elif delta.get("type") == "input_json_delta":
                    oai_i = block_tool.get(obj.get("index", 0), 0)
                    yield {"object": "chat.completion.chunk", "model": model, "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": [{"index": oai_i,
                                                  "function": {"arguments": delta.get("partial_json", "")}}]},
                        "finish_reason": None}]}
            elif etype == "message_delta":
                finish = _STOP_TO_FINISH.get((obj.get("delta") or {}).get("stop_reason"), "stop")
                usage.update(obj.get("usage") or {})
            elif etype == "error":
                # Without this branch the error event falls through and the stream
                # ends with finish_reason "stop": the client sees an empty
                # successful completion instead of the upstream failure.
                err = obj.get("error") or {}
                yield {"object": "chat.completion.chunk", "model": model, "choices": [{
                    "index": 0, "delta": {"content": None},
                    "finish_reason": None,
                }], "error": {
                    "message": err.get("message") or "upstream error",
                    "type": err.get("type") or "upstream_error",
                }}
                return
            elif etype == "message_stop":
                break
        final = {"object": "chat.completion.chunk", "model": model,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish or "stop"}]}
        if usage:
            final["usage"] = {
                **_cache_usage_fields(usage),
                "prompt_tokens": _prompt_tokens(usage),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": _prompt_tokens(usage) + usage.get("output_tokens", 0),
            }
        yield final
        yield None


class AnthropicInbound(InboundAdapter):
    name = "anthropic"

    def to_canonical_request(self, body: dict) -> dict:
        return _anthropic_to_openai_request(body)

    def render_response(self, canonical: bytes) -> bytes:
        try:
            data = json.loads(canonical)
        except (ValueError, TypeError):
            return canonical
        if "error" in data and "choices" not in data:
            return canonical
        return json.dumps(_openai_response_to_anthropic(data)).encode("utf-8")

    def render_stream(self, chunks: Iterator[dict | None]) -> Iterator[bytes]:
        started = False
        text_open = False
        text_index = None
        next_index = 0
        tool_index: dict[int, int] = {}   # openai tool index -> anthropic block index
        model = ""
        finish = None
        usage: dict = {}
        msg_id = f"msg_{int(time.time()*1000):x}"

        def _start():
            nonlocal started
            started = True
            return sse_event("message_start", {"type": "message_start", "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {**_anthropic_usage_from_canonical(usage), "output_tokens": 0}}})

        for chunk in chunks:
            if chunk is None:
                break
            model = chunk.get("model") or model
            if chunk.get("usage"):
                usage = chunk["usage"]
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            if not started:
                yield _start()
            content = delta.get("content")
            if content:
                if not text_open:
                    text_index = next_index
                    next_index += 1
                    text_open = True
                    yield sse_event("content_block_start", {
                        "type": "content_block_start", "index": text_index,
                        "content_block": {"type": "text", "text": ""}})
                yield sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": text_index,
                    "delta": {"type": "text_delta", "text": content}})
            for tc in delta.get("tool_calls") or []:
                oai_i = tc.get("index", 0)
                fn = tc.get("function") or {}
                if oai_i not in tool_index:
                    ai = next_index
                    next_index += 1
                    tool_index[oai_i] = ai
                    yield sse_event("content_block_start", {
                        "type": "content_block_start", "index": ai,
                        "content_block": {"type": "tool_use", "id": tc.get("id") or f"toolu_{ai}",
                                          "name": fn.get("name"), "input": {}}})
                ai = tool_index[oai_i]
                if fn.get("arguments"):
                    yield sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": ai,
                        "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]}})

        if not started:
            yield _start()
        if text_open:
            yield sse_event("content_block_stop", {"type": "content_block_stop", "index": text_index})
        for ai in sorted(tool_index.values()):
            yield sse_event("content_block_stop", {"type": "content_block_stop", "index": ai})
        yield sse_event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": _FINISH_TO_STOP.get(finish, "end_turn"), "stop_sequence": None},
            "usage": {**(_anthropic_usage_from_canonical(usage) if usage else {}),
                      "output_tokens": usage.get("completion_tokens", 0)}})
        yield sse_event("message_stop", {"type": "message_stop"})


register_outbound(AnthropicOutbound())
register_inbound(AnthropicInbound())
