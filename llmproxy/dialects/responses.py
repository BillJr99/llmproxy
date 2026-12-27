"""OpenAI **Responses API** inbound dialect (``POST /v1/responses``).

The Responses API is the shape newer OpenAI-ecosystem agents speak, and until
now llmproxy had no route for it at all: such a request fell through to the
generic ``/v1/<subpath>`` passthrough, which resolves a provider directly and
has no cycling engine behind it, so a virtual model like ``llmproxy/free``
simply failed there. This module gives the Responses shape the same treatment
Anthropic Messages and Gemini already get — translate to the canonical OpenAI
chat form on the way in, route it through the full virtual-model machinery
(capacity ordering, capability ordering, context fit, failover), and render the
result back — so an agent that speaks Responses gets free-tier failover like
everything else.

Three shapes have to be reconciled:

* **Input.** ``input`` is a string or a list of *items*, where an item is a
  message, a ``function_call``, or a ``function_call_output``. Chat's flat
  ``messages`` list has a slot for each of those, so the mapping is total.
* **Output.** A chat completion has one ``message`` carrying optional
  ``tool_calls``; a Response has an ``output`` *array* whose entries are
  ``message`` and ``function_call`` items. One choice fans out to several items.
* **Streaming.** Chat streams homogeneous ``chat.completion.chunk`` deltas;
  Responses streams a typed, ordered event vocabulary with a running
  ``sequence_number``. ``ResponsesStreamRenderer`` below is the state machine
  that turns one into the other.

Statefulness (``store`` / ``previous_response_id``) is supported on a
best-effort basis against a bounded in-process store. See ``_ResponseStore``
for exactly what that does and does not promise.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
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

# How many conversations the store keeps is a property of the storage now, and
# lives with it in state.py as MAX_STORED_RESPONSES, so the cap and the thing it
# bounds cannot drift apart.
#
# (The comment that used to sit here described a max_output_tokens default that
# no longer exists as a constant -- to_canonical_request passes the value
# straight through -- and had come to sit above an unrelated number.)


def _new_id(prefix: str) -> str:
    """A Responses-style opaque id (``resp_``/``msg_``/``fc_`` + hex)."""
    return f"{prefix}_{uuid.uuid4().hex}"


# ---------------------------------------------------------------------------
# Best-effort conversation store
# ---------------------------------------------------------------------------

class _ResponseStore:
    """Bounded store backing ``previous_response_id``.

    The real Responses API keeps conversation state server-side, so an agent may
    send only its newest turn and reference the previous response by id. llmproxy
    is otherwise entirely stateless, so this is the one place that holds
    conversation data, and it is deliberately modest about it:

    * **Shared between workers when they share state at all.** The storage lives
      in ``llmproxy.state``; with one worker it is a dict in this process, and
      with several it is the shared store they all read. It used to be per
      process unconditionally, which made this the worst-behaved thing in the
      proxy under ``server.workers > 1``: a transcript saved by one worker drew
      a **400** from another, for roughly (N-1)/N of requests. Everything else
      merely routed worse when it was not shared; this was a hard error.
    * **Not durable.** Nothing survives a restart, by design — the shared store
      is truncated at boot, so it matches the single-worker behaviour rather
      than quietly outliving a deploy.
    * **Bounded.** At most ``MAX_STORED_RESPONSES`` conversations, evicted
      oldest-first, plus a whole-store size cap in compressed bytes and a
      2-hour-unused expiry, so a long-running proxy cannot grow without limit.
      A single transcript over the size cap is not kept.
    * **Off by default.** ``server.store_responses`` false (the default) keeps
      nothing, even for ``store: true`` — except for clients named in
      ``server.store_responses_for``. ``store: false`` on the request always
      skips saving.

    A client that gets ``previous_response_id`` wrong is still told so with a
    clear 400, rather than being answered without its own history — which would
    produce a confidently wrong reply. The difference is that being wrong now
    means the id really is unknown, not that the request reached the wrong
    worker.
    """

    def _backend(self):
        # Imported per call rather than at module scope: the dialect layer is
        # imported while server.py is still being defined, and state.py must not
        # become part of that cycle.
        from ..state import get_backend
        return get_backend()

    def save(self, response_id: str, messages: list[dict]) -> bool:
        return bool(self._backend().store_response(response_id, messages))

    def get(self, response_id: str) -> list[dict] | None:
        return self._backend().load_response(response_id)

    def delete(self, response_id: str) -> bool:
        return self._backend().delete_response(response_id)

    def clear(self) -> None:
        self._backend().clear_responses()


STORE = _ResponseStore()


class UnknownPreviousResponse(ValueError):
    """Raised when ``previous_response_id`` names a conversation we do not hold.

    Surfaced to the client as a 400. Answering without the referenced history
    would silently drop most of the conversation and produce a confident,
    wrong answer, which is worse than an explicit error.
    """


# The request's resolved transcript and store preference, handed from
# ``to_canonical_request`` to whichever render method runs next. Flask serves a
# request on one thread (gthread), so thread-local state is the right scope; the
# dialect layer deliberately does not import Flask, so ``g`` is not an option.
_pending = threading.local()


def _set_pending(messages: list[dict], store: bool) -> None:
    _pending.messages = messages
    _pending.store = store


def _take_pending() -> tuple[list[dict], bool]:
    messages = getattr(_pending, "messages", None)
    store = getattr(_pending, "store", False)
    _pending.messages = None
    _pending.store = False
    return (messages or []), bool(store)


# ---------------------------------------------------------------------------
# Responses request  ->  canonical OpenAI chat
# ---------------------------------------------------------------------------

def _content_to_text(content) -> str:
    """Flatten Responses content (string or typed parts) to plain text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    out: list[str] = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
        elif isinstance(part, dict) and part.get("type") in (
            "input_text", "output_text", "text", "summary_text", "refusal",
        ):
            out.append(part.get("text") or part.get("refusal") or "")
    return "".join(out)


def _content_to_canonical(content):
    """Responses content -> canonical chat content, keeping images as parts.

    Text-only content collapses to a plain string, which is what the rest of the
    proxy expects and what keeps a simple request simple. Content carrying an
    image stays a parts list so ``_request_has_image`` can still see it and route
    to a vision-capable model.
    """
    if isinstance(content, str) or not isinstance(content, list):
        return _content_to_text(content)
    parts: list[dict] = []
    has_image = False
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("input_image", "image_url"):
            has_image = True
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            image: dict = {"type": "image_url", "image_url": {"url": url or ""}}
            if part.get("detail"):
                image["image_url"]["detail"] = part["detail"]
            parts.append(image)
        elif ptype in ("input_text", "output_text", "text", "summary_text"):
            parts.append({"type": "text", "text": part.get("text", "")})
        elif ptype == "refusal":
            parts.append({"type": "text", "text": part.get("refusal", "")})
    if not has_image:
        return "".join(p.get("text", "") for p in parts)
    return parts


def _input_to_messages(value) -> list[dict]:
    """``input`` (string or item list) -> canonical chat messages.

    Handles all three item kinds the Responses API defines: messages (including
    the bare ``{"role", "content"}`` form), ``function_call`` items emitted by a
    previous assistant turn, and ``function_call_output`` items carrying a tool
    result. Consecutive ``function_call`` items collapse onto one assistant
    message, which is how chat represents parallel tool calls.
    """
    if isinstance(value, str):
        return [{"role": "user", "content": value}] if value else []
    if not isinstance(value, list):
        return []

    messages: list[dict] = []
    pending_calls: list[dict] = []

    def flush_calls() -> None:
        if pending_calls:
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": list(pending_calls),
            })
            pending_calls.clear()

    for item in value:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "function_call":
            pending_calls.append({
                "id": item.get("call_id") or item.get("id") or "",
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments") or "{}",
                },
            })
            continue
        flush_calls()
        if itype == "function_call_output":
            output = item.get("output")
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id") or item.get("id") or "",
                "content": output if isinstance(output, str) else json.dumps(output),
            })
            continue
        if itype in (None, "message") and item.get("role"):
            messages.append({
                "role": item["role"],
                "content": _content_to_canonical(item.get("content")),
            })
            continue
        if itype in ("reasoning", "item_reference"):
            # Reasoning items are the model's own scratch work and carry no
            # instruction for the next turn; item references point into the
            # server-side store this proxy does not reproduce. Both are dropped
            # rather than guessed at.
            continue
    flush_calls()
    return messages


def _tools_to_canonical(tools) -> list[dict]:
    """Responses tools (flat) -> chat tools (nested under ``function``).

    Non-function built-ins (web search, file search, code interpreter) are
    dropped: they are executed by OpenAI's own infrastructure, and there is
    nothing behind llmproxy that could run them. Passing them through would
    advertise a capability no upstream in the pool actually has.
    """
    out: list[dict] = []
    if not isinstance(tools, list):
        return out
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") not in (None, "function"):
            continue
        # Both the flat Responses shape and the nested chat shape are accepted,
        # since SDKs in the wild send each.
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not name:
            continue
        entry: dict = {
            "type": "function",
            "function": {
                "name": name,
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            },
        }
        if fn.get("strict") is not None:
            entry["function"]["strict"] = fn["strict"]
        out.append(entry)
    return out


def _tool_choice_to_canonical(choice):
    """Responses ``tool_choice`` -> the chat spelling."""
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        if choice.get("type") == "function" and choice.get("name"):
            return {"type": "function", "function": {"name": choice["name"]}}
        if isinstance(choice.get("function"), dict):
            return choice
    return None


def _responses_to_canonical(body: dict) -> dict:
    """Translate a Responses request body into a canonical chat payload."""
    messages: list[dict] = []

    previous = body.get("previous_response_id")
    if previous:
        prior = STORE.get(previous)
        if prior is None:
            raise UnknownPreviousResponse(previous)
        messages.extend(prior)

    instructions = body.get("instructions")
    if instructions:
        # ``instructions`` replaces the system prompt for this turn rather than
        # appending to a stored one, matching the real API's documented behavior.
        messages = [m for m in messages if m.get("role") != "system"]
        messages.insert(0, {"role": "system", "content": _content_to_text(instructions)})

    messages.extend(_input_to_messages(body.get("input")))

    payload: dict = {"model": body.get("model", ""), "messages": messages}

    if body.get("max_output_tokens") is not None:
        payload["max_tokens"] = body["max_output_tokens"]
    for key in ("temperature", "top_p", "top_logprobs", "seed", "user"):
        if body.get(key) is not None:
            payload[key] = body[key]
    if body.get("stream"):
        payload["stream"] = True
    if body.get("parallel_tool_calls") is not None:
        payload["parallel_tool_calls"] = body["parallel_tool_calls"]
    if body.get("metadata") is not None:
        payload["metadata"] = body["metadata"]
    # Caching fields ride along untouched: the key and retention are OpenAI's,
    # prompt_cache_options is OpenAI's explicit mode (GPT-5.6+), and a top-level
    # cache_control is the automatic form OpenRouter accepts on Responses.
    for key in ("prompt_cache_key", "prompt_cache_retention", "prompt_cache_options",
                "cache_control"):
        if body.get(key) is not None:
            payload[key] = body[key]

    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        payload["reasoning_effort"] = reasoning["effort"]
    elif reasoning:
        payload["reasoning"] = reasoning

    text = body.get("text")
    if isinstance(text, dict) and isinstance(text.get("format"), dict):
        fmt = text["format"]
        if fmt.get("type") == "json_schema":
            # Responses inlines the schema; chat nests it under ``json_schema``.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    k: v for k, v in fmt.items() if k != "type"
                },
            }
        elif fmt.get("type"):
            payload["response_format"] = {"type": fmt["type"]}

    tools = _tools_to_canonical(body.get("tools"))
    if tools:
        payload["tools"] = tools
        choice = _tool_choice_to_canonical(body.get("tool_choice"))
        if choice is not None:
            payload["tool_choice"] = choice

    # ``store`` defaults to true in the real API; honor that so a follow-up
    # request carrying previous_response_id finds its history.
    store = body.get("store")
    _set_pending(messages, True if store is None else bool(store))
    return payload


# ---------------------------------------------------------------------------
# canonical chat response  ->  Responses object
# ---------------------------------------------------------------------------

_FINISH_TO_STATUS = {
    "stop": "completed",
    "tool_calls": "completed",
    "function_call": "completed",
    "length": "incomplete",
    "content_filter": "incomplete",
}


def _output_items_from_message(message: dict) -> tuple[list[dict], str]:
    """Split one chat message into Responses ``output`` items.

    Returns ``(items, output_text)``. A message carrying both prose and tool
    calls produces a ``message`` item followed by one ``function_call`` item per
    call, which is the ordering the Responses SDKs expect.
    """
    items: list[dict] = []
    text = message.get("content")
    if isinstance(text, list):
        text = "".join(
            p.get("text", "") for p in text if isinstance(p, dict)
        )
    text = text or ""
    refusal = message.get("refusal")
    if text or (not message.get("tool_calls") and not refusal):
        items.append({
            "type": "message",
            "id": _new_id("msg"),
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    if refusal:
        items.append({
            "type": "message",
            "id": _new_id("msg"),
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": refusal}],
        })
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        items.append({
            "type": "function_call",
            "id": _new_id("fc"),
            "call_id": call.get("id", ""),
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments") or "{}",
            "status": "completed",
        })
    return items, text


def _usage_to_responses(usage) -> dict | None:
    """Chat usage -> the Responses counter names."""
    if not isinstance(usage, dict):
        return None
    out = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        out["input_tokens_details"] = {"cached_tokens": details["cached_tokens"]}
        if details.get("cache_write_tokens") is not None:
            out["input_tokens_details"]["cache_write_tokens"] = details["cache_write_tokens"]
    return out


def _build_response_object(
    data: dict,
    *,
    response_id: str | None = None,
    status: str | None = None,
) -> tuple[dict, str]:
    """Canonical chat completion dict -> a Responses object. Returns (obj, text)."""
    choices = data.get("choices") or []
    message = {}
    finish = None
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        finish = choices[0].get("finish_reason")
    items, text = _output_items_from_message(message if isinstance(message, dict) else {})
    rid = response_id or _new_id("resp")
    obj: dict = {
        "id": rid,
        "object": "response",
        "created_at": data.get("created") or int(time.time()),
        "status": status or _FINISH_TO_STATUS.get(finish or "stop", "completed"),
        "model": data.get("model", ""),
        "output": items,
        # The SDKs expose ``output_text`` as a convenience accessor; providing it
        # directly saves every caller from re-walking ``output``.
        "output_text": text,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": (
            {"reason": "max_output_tokens"} if finish == "length" else None
        ),
        "metadata": None,
    }
    usage = _usage_to_responses(data.get("usage"))
    if usage:
        obj["usage"] = usage
    return obj, text


def effective_store(server_cfg: dict, requested_raw: object, user_agent: str | None) -> bool:
    """Whether this turn's transcript is kept, from config and request.

    ``server.store_responses`` off (the default) keeps nothing, even when the
    request says ``store: true`` — except for clients named in
    ``server.store_responses_for`` (User-Agent prefix before "/", no case).
    When it is on, a request is kept unless it says ``store: false``.
    """
    from ..state import store_client_allowed, store_limits

    requested = None if requested_raw is None else bool(requested_raw)
    enabled, prefixes, _max_bytes = store_limits(server_cfg)
    if enabled:
        return requested is not False
    if requested is True or requested is None:
        return store_client_allowed(user_agent, prefixes)
    return False


def apply_store_policy(server_cfg: dict, requested_raw: object, user_agent: str | None) -> bool:
    """Recompute the pending store flag from server policy.

    The adapter records what the request asked for, but only the server sees
    the config and the User-Agent, so the server calls this right after the
    adapter parsed the request. _take_pending clears as it reads, so the
    messages are carried over and only the flag is replaced. Returns the
    effective decision, so the server can scope the response cache by it: a
    cached reply must echo the store outcome of the request that gets it.
    """
    messages, _wanted = _take_pending()
    effective = effective_store(server_cfg, requested_raw, user_agent)
    _set_pending(messages, effective)
    return effective


def _remember(response_id: str, assistant_message: dict) -> bool:
    """Persist this turn's transcript so a follow-up can reference it.

    Returns whether the transcript was kept (caps can still refuse it).
    """
    messages, store = _take_pending()
    if not store:
        return False
    full = list(messages)
    if assistant_message:
        full.append(assistant_message)
    return STORE.save(response_id, full)


# ---------------------------------------------------------------------------
# Streaming: canonical chunks -> the typed Responses event vocabulary
# ---------------------------------------------------------------------------

class ResponsesStreamRenderer:
    """State machine turning canonical chat chunks into Responses SSE events.

    Chat streams one flat sequence of deltas. Responses streams a *structured*
    lifecycle: the response opens, output items are added and completed in order,
    text arrives as deltas inside a content part, and tool-call arguments arrive
    as their own delta type. Every event carries a monotonic
    ``sequence_number``.

    The renderer therefore has to do three things the chat stream does not:
    track which output item is currently open, emit the matching ``.added`` and
    ``.done`` bookends around it, and accumulate the full text and argument
    strings so the ``.done`` events and the final response object can carry
    them.
    """

    def __init__(self) -> None:
        self.seq = 0
        self.response_id = _new_id("resp")
        self.model = ""
        self.created = int(time.time())
        self.text_parts: list[str] = []
        self.tool_calls: dict[int, dict] = {}
        self.output_index = 0
        self.message_item_id: str | None = None
        self.message_open = False
        self.open_tool_index: int | None = None
        self.finish_reason: str | None = None
        self.usage: dict | None = None

    # — helpers —

    def _event(self, name: str, payload: dict) -> bytes:
        payload = {"type": name, "sequence_number": self.seq, **payload}
        self.seq += 1
        return sse_event(name, payload)

    def _skeleton(self, status: str) -> dict:
        return {
            "id": self.response_id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "model": self.model,
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "error": None,
            "incomplete_details": None,
            "metadata": None,
        }

    # — lifecycle —

    def start(self) -> Iterator[bytes]:
        yield self._event("response.created", {"response": self._skeleton("in_progress")})
        yield self._event("response.in_progress", {"response": self._skeleton("in_progress")})

    def _open_message(self) -> Iterator[bytes]:
        if self.message_open:
            return
        self.message_open = True
        self.message_item_id = _new_id("msg")
        yield self._event("response.output_item.added", {
            "output_index": self.output_index,
            "item": {
                "type": "message", "id": self.message_item_id,
                "status": "in_progress", "role": "assistant", "content": [],
            },
        })
        yield self._event("response.content_part.added", {
            "item_id": self.message_item_id,
            "output_index": self.output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        })

    def _close_message(self) -> Iterator[bytes]:
        if not self.message_open:
            return
        text = "".join(self.text_parts)
        yield self._event("response.output_text.done", {
            "item_id": self.message_item_id,
            "output_index": self.output_index,
            "content_index": 0,
            "text": text,
        })
        yield self._event("response.content_part.done", {
            "item_id": self.message_item_id,
            "output_index": self.output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": text, "annotations": []},
        })
        yield self._event("response.output_item.done", {
            "output_index": self.output_index,
            "item": {
                "type": "message", "id": self.message_item_id, "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            },
        })
        self.message_open = False
        self.output_index += 1

    def _close_tool(self, index: int) -> Iterator[bytes]:
        call = self.tool_calls.get(index)
        if not call or not call.get("_open"):
            return
        yield self._event("response.function_call_arguments.done", {
            "item_id": call["item_id"],
            "output_index": call["output_index"],
            "arguments": call["arguments"],
        })
        yield self._event("response.output_item.done", {
            "output_index": call["output_index"],
            "item": {
                "type": "function_call", "id": call["item_id"],
                "call_id": call["call_id"], "name": call["name"],
                "arguments": call["arguments"], "status": "completed",
            },
        })
        call["_open"] = False

    def handle(self, chunk: dict) -> Iterator[bytes]:
        """Emit the events implied by one canonical chat chunk."""
        if chunk.get("model"):
            self.model = chunk["model"]
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            if content:
                # Text after a tool call means the model went back to prose;
                # close the open call so items stay properly nested.
                if self.open_tool_index is not None:
                    yield from self._close_tool(self.open_tool_index)
                    self.open_tool_index = None
                yield from self._open_message()
                self.text_parts.append(content)
                yield self._event("response.output_text.delta", {
                    "item_id": self.message_item_id,
                    "output_index": self.output_index,
                    "content_index": 0,
                    "delta": content,
                })
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                yield from self._handle_tool_delta(tc)

    def _handle_tool_delta(self, tc: dict) -> Iterator[bytes]:
        index = tc.get("index", 0)
        fn = tc.get("function") or {}
        if index not in self.tool_calls:
            # A new call starts: finish whatever item was open before it.
            yield from self._close_message()
            if self.open_tool_index is not None and self.open_tool_index != index:
                yield from self._close_tool(self.open_tool_index)
            item_id = _new_id("fc")
            self.tool_calls[index] = {
                "item_id": item_id,
                "call_id": tc.get("id") or item_id,
                "name": fn.get("name", ""),
                "arguments": "",
                "output_index": self.output_index,
                "_open": True,
            }
            self.output_index += 1
            self.open_tool_index = index
            yield self._event("response.output_item.added", {
                "output_index": self.tool_calls[index]["output_index"],
                "item": {
                    "type": "function_call", "id": item_id,
                    "call_id": self.tool_calls[index]["call_id"],
                    "name": self.tool_calls[index]["name"],
                    "arguments": "", "status": "in_progress",
                },
            })
        call = self.tool_calls[index]
        if tc.get("id") and not call["call_id"].startswith("call"):
            call["call_id"] = tc["id"]
        if fn.get("name"):
            call["name"] = fn["name"]
        fragment = fn.get("arguments")
        if fragment:
            call["arguments"] += fragment
            yield self._event("response.function_call_arguments.delta", {
                "item_id": call["item_id"],
                "output_index": call["output_index"],
                "delta": fragment,
            })

    def finish(self) -> Iterator[bytes]:
        yield from self._close_message()
        for index in list(self.tool_calls):
            yield from self._close_tool(index)
        items: list[dict] = []
        if self.text_parts:
            items.append({
                "type": "message", "id": self.message_item_id or _new_id("msg"),
                "status": "completed", "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "".join(self.text_parts),
                    "annotations": [],
                }],
            })
        for _index, call in sorted(self.tool_calls.items()):
            items.append({
                "type": "function_call", "id": call["item_id"],
                "call_id": call["call_id"], "name": call["name"],
                "arguments": call["arguments"], "status": "completed",
            })
        status = _FINISH_TO_STATUS.get(self.finish_reason or "stop", "completed")
        final = self._skeleton(status)
        final["output"] = items
        final["output_text"] = "".join(self.text_parts)
        if self.finish_reason == "length":
            final["incomplete_details"] = {"reason": "max_output_tokens"}
        usage = _usage_to_responses(self.usage)
        if usage:
            final["usage"] = usage
        # Record the turn before the terminal event, so a client that
        # immediately follows up with previous_response_id cannot lose the race.
        # The reply echoes whether the transcript was really kept.
        final["store"] = _remember(self.response_id, self._assistant_message())
        event = "response.incomplete" if status == "incomplete" else "response.completed"
        yield self._event(event, {"response": final})

    def _assistant_message(self) -> dict:
        message: dict = {"role": "assistant", "content": "".join(self.text_parts) or None}
        calls = [
            {
                "id": c["call_id"], "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for _i, c in sorted(self.tool_calls.items())
        ]
        if calls:
            message["tool_calls"] = calls
        return message


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class ResponsesInbound(InboundAdapter):
    """``POST /v1/responses`` in, canonical OpenAI chat out (and back)."""

    name = "responses"
    is_identity = False

    def to_canonical_request(self, body: dict) -> dict:
        return _responses_to_canonical(body)

    def render_response(self, canonical: bytes) -> bytes:
        try:
            data = json.loads(canonical)
        except (ValueError, TypeError):
            return canonical
        if not isinstance(data, dict):
            return canonical
        if data.get("error") and not data.get("choices"):
            # Upstream errors keep their own shape; the route sets the status.
            return canonical
        obj, _text = _build_response_object(data)
        choices = data.get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
        obj["store"] = _remember(obj["id"], message if isinstance(message, dict) else {})
        return json.dumps(obj).encode("utf-8")

    def render_stream(self, chunks: Iterator[dict | None]) -> Iterator[bytes]:
        renderer = ResponsesStreamRenderer()
        yield from renderer.start()
        for chunk in chunks:
            if chunk is None:  # the chat [DONE] sentinel has no Responses analogue
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                yield renderer._event("error", {
                    "code": None,
                    "message": (chunk["error"] or {}).get("message", "Upstream error."),
                    "param": None,
                })
                continue
            yield from renderer.handle(chunk)
        yield from renderer.finish()


register_inbound(ResponsesInbound())


# ---------------------------------------------------------------------------
# Outbound: canonical OpenAI chat  ->  a Responses-API upstream
# ---------------------------------------------------------------------------
#
# The reverse of everything above. Some upstream models answer only on
# ``POST /v1/responses`` (OpenAI's -pro reasoning models and its *-codex line),
# so a provider with ``"protocol": "responses"``
# gets its canonical chat request rewritten into a Response request, and the
# Response (or its typed event stream) parsed back into canonical chat. The
# request is sent with ``store: false``: llmproxy already carries the full
# transcript in every request, so nothing needs to live upstream.

# Canonical keys that carry over to a Responses request unchanged.
_OUTBOUND_PASSTHROUGH_KEYS = (
    "model", "temperature", "top_p", "parallel_tool_calls", "user", "metadata",
    "service_tier", "prompt_cache_key", "safety_identifier", "top_logprobs",
    "prompt_cache_retention", "prompt_cache_options",
)


def _canonical_content_to_input_parts(content, role: str):
    """Canonical chat content -> Responses message content.

    Plain text stays a string (the "easy" input message form, valid for every
    role). A parts list keeps images: ``image_url`` parts become
    ``input_image`` and text parts ``input_text`` (``output_text`` for an
    assistant turn, which is the only part type the API accepts there).
    """
    if not isinstance(content, list):
        return "" if content is None else (content if isinstance(content, str) else str(content))
    text_type = "output_text" if role == "assistant" else "input_text"
    parts: list[dict] = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": text_type, "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "image_url" or "image_url" in part:
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            item: dict = {"type": "input_image", "image_url": url or ""}
            if isinstance(image, dict) and image.get("detail"):
                item["detail"] = image["detail"]
            parts.append(item)
        elif ptype in ("text", "input_text", "output_text"):
            parts.append({"type": text_type, "text": part.get("text", "")})
    if all(p.get("type") == text_type for p in parts):
        return "".join(p.get("text", "") for p in parts)
    return parts


def _canonical_messages_to_input(messages) -> tuple[str, list[dict]]:
    """Canonical chat ``messages`` -> ``(instructions, input items)``.

    System and developer turns are joined into ``instructions``; assistant tool
    calls become ``function_call`` items and ``tool`` turns become
    ``function_call_output`` items, keyed by the same call id.
    """
    instructions: list[str] = []
    items: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("system", "developer"):
            text = _content_to_text(content) if isinstance(content, list) else (content or "")
            if text:
                instructions.append(text)
        elif role == "tool":
            output = content if isinstance(content, str) else _content_to_text(content)
            items.append({
                "type": "function_call_output",
                "call_id": msg.get("tool_call_id", ""),
                "output": output or "",
            })
        elif role == "assistant":
            converted = _canonical_content_to_input_parts(content, "assistant")
            if converted:
                items.append({"role": "assistant", "content": converted})
            for call in msg.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                items.append({
                    "type": "function_call",
                    "call_id": call.get("id", ""),
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments") or "{}",
                })
        else:
            items.append({
                "role": "user",
                "content": _canonical_content_to_input_parts(content, "user"),
            })
    return "\n\n".join(instructions), items


def _canonical_tools_to_responses(tools) -> list[dict]:
    """Chat ``{type: function, function: {...}}`` tools -> flat Responses tools."""
    out: list[dict] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            flat: dict = {"type": "function", "name": fn.get("name", "")}
            for key in ("description", "parameters", "strict"):
                if key in fn:
                    flat[key] = fn[key]
            out.append(flat)
        else:
            out.append(tool)  # already Responses-shaped (or a built-in tool)
    return out


def _canonical_tool_choice_to_responses(choice):
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = (choice.get("function") or {}).get("name") or choice.get("name", "")
        return {"type": "function", "name": name}
    return choice


def _canonical_to_responses_request(payload: dict) -> dict:
    """Canonical OpenAI chat request -> a ``POST /v1/responses`` body."""
    instructions, items = _canonical_messages_to_input(payload.get("messages"))
    body: dict = {k: payload[k] for k in _OUTBOUND_PASSTHROUGH_KEYS if k in payload}
    body["input"] = items
    if instructions:
        body["instructions"] = instructions
    body["store"] = False
    if payload.get("stream"):
        body["stream"] = True
    max_out = payload.get("max_completion_tokens", payload.get("max_tokens"))
    if max_out is not None:
        body["max_output_tokens"] = max_out
    if payload.get("reasoning_effort"):
        body["reasoning"] = {"effort": payload["reasoning_effort"]}
    elif isinstance(payload.get("reasoning"), dict):
        body["reasoning"] = payload["reasoning"]
    if payload.get("tools"):
        body["tools"] = _canonical_tools_to_responses(payload["tools"])
    if "tool_choice" in payload:
        body["tool_choice"] = _canonical_tool_choice_to_responses(payload["tool_choice"])
    rf = payload.get("response_format")
    if isinstance(rf, dict):
        if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), dict):
            body["text"] = {"format": {"type": "json_schema", **rf["json_schema"]}}
        elif rf.get("type") in ("json_object", "text"):
            body["text"] = {"format": {"type": rf["type"]}}
    return body


def _responses_usage_to_canonical(usage) -> dict | None:
    """Responses counter names -> chat usage."""
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("input_tokens", 0) or 0
    completion = usage.get("output_tokens", 0) or 0
    out: dict = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": usage.get("total_tokens") or prompt + completion,
    }
    details = usage.get("input_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        out["prompt_tokens_details"] = {"cached_tokens": details["cached_tokens"]}
        if details.get("cache_write_tokens") is not None:
            out["prompt_tokens_details"]["cache_write_tokens"] = details["cache_write_tokens"]
    out_details = usage.get("output_tokens_details")
    if isinstance(out_details, dict) and out_details.get("reasoning_tokens") is not None:
        out["completion_tokens_details"] = {"reasoning_tokens": out_details["reasoning_tokens"]}
    return out


def _responses_finish_reason(data: dict, has_calls: bool) -> str:
    if has_calls:
        return "tool_calls"
    if data.get("status") == "incomplete":
        reason = (data.get("incomplete_details") or {}).get("reason")
        return "content_filter" if reason == "content_filter" else "length"
    return "stop"


def _responses_response_to_canonical(data: dict) -> dict:
    """A Response object -> a canonical chat completion."""
    text_parts: list[str] = []
    refusal: list[str] = []
    calls: list[dict] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "output_text":
                    text_parts.append(part.get("text", ""))
                elif part.get("type") == "refusal":
                    refusal.append(part.get("refusal", ""))
        elif itype == "function_call":
            calls.append({
                "id": item.get("call_id") or item.get("id", ""),
                "type": "function",
                "function": {"name": item.get("name", ""),
                             "arguments": item.get("arguments") or "{}"},
            })
        # reasoning items carry no user-visible text in the chat schema
    message: dict = {"role": "assistant", "content": "".join(text_parts) or None}
    if calls:
        message["tool_calls"] = calls
    if refusal:
        message["refusal"] = "".join(refusal)
    out: dict = {
        "id": data.get("id", _new_id("resp")),
        "object": "chat.completion",
        "created": data.get("created_at") or int(time.time()),
        "model": data.get("model", ""),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": _responses_finish_reason(data, bool(calls)),
        }],
    }
    usage = _responses_usage_to_canonical(data.get("usage"))
    if usage:
        out["usage"] = usage
    return out


def _chunk(model: str, delta: dict, finish=None) -> dict:
    return {"object": "chat.completion.chunk", "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class ResponsesOutbound(OutboundAdapter):
    """Canonical OpenAI chat out to a ``POST {base_url}/responses`` upstream.

    Only chat is rewritten. A Responses upstream is still an OpenAI-shaped API,
    so every other endpoint (``embeddings``, the legacy ``completions`` probe)
    is forwarded to ``{base_url}/{endpoint}`` untouched, exactly as the
    ``openai`` protocol would, and its reply is left as is. That is what lets a
    single ``openai`` provider set ``"protocol": "responses"`` without losing
    embeddings.
    """

    name = "responses"

    def build_request(self, endpoint, base_url, provider_cfg, payload, *, stream, forwarded_headers):
        headers = {"Content-Type": "application/json", **(forwarded_headers or {})}
        api_key = provider_api_key(provider_cfg)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if endpoint != "chat/completions":
            return f"{base_url}/{endpoint}", headers, payload
        return f"{base_url}/responses", headers, _canonical_to_responses_request(payload)

    def translate_response(self, content: bytes) -> bytes:
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            return content
        # Only a Response object is translated. Error bodies, and the replies
        # of endpoints forwarded untouched (an embeddings list, a legacy
        # text_completion), carry no ``output`` array and pass through as is.
        if not isinstance(data, dict) or not isinstance(data.get("output"), list):
            return content
        return json.dumps(_responses_response_to_canonical(data)).encode("utf-8")

    def parse_stream(self, byte_iter: Iterable[bytes]) -> Iterator[dict | None]:
        model = ""
        started = False
        item_tool: dict[int, int] = {}   # Responses output_index -> chat tool index
        final: dict | None = None
        for event, data in iter_sse_events(byte_iter):
            try:
                obj = json.loads(data)
            except (ValueError, TypeError):
                continue
            if not isinstance(obj, dict):
                continue
            etype = obj.get("type") or event
            if etype in ("response.created", "response.in_progress"):
                model = (obj.get("response") or {}).get("model", model) or model
                if not started:
                    started = True
                    yield _chunk(model, {"role": "assistant"})
            elif etype == "response.output_text.delta":
                yield _chunk(model, {"content": obj.get("delta", "")})
            elif etype == "response.refusal.delta":
                yield _chunk(model, {"refusal": obj.get("delta", "")})
            elif etype == "response.output_item.added":
                item = obj.get("item") or {}
                if item.get("type") == "function_call":
                    idx = len(item_tool)
                    item_tool[obj.get("output_index", idx)] = idx
                    yield _chunk(model, {"tool_calls": [{
                        "index": idx,
                        "id": item.get("call_id") or item.get("id", ""),
                        "type": "function",
                        "function": {"name": item.get("name", ""),
                                     "arguments": item.get("arguments") or ""},
                    }]})
            elif etype == "response.function_call_arguments.delta":
                idx = item_tool.get(obj.get("output_index", 0), 0)
                yield _chunk(model, {"tool_calls": [{
                    "index": idx, "function": {"arguments": obj.get("delta", "")}}]})
            elif etype in ("response.completed", "response.incomplete"):
                final = obj.get("response") or {}
                break
            elif etype in ("response.failed", "error"):
                err = (obj.get("response") or {}).get("error") or obj.get("error") or obj
                message = err.get("message") if isinstance(err, dict) else None
                yield {"error": {"message": message or "Upstream Responses stream failed.",
                                 "type": "upstream_error"}}
                final = obj.get("response") or {}
                break
        final = final or {}
        model = final.get("model") or model
        last = _chunk(model, {}, _responses_finish_reason(final, bool(item_tool)))
        usage = _responses_usage_to_canonical(final.get("usage"))
        if usage:
            last["usage"] = usage
        yield last
        yield None


register_outbound(ResponsesOutbound())
