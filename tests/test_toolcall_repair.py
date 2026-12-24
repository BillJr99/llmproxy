"""Unit tests for llmproxy.toolcall_repair: adapters, repair, validator, streaming.

The captures are shaped after each family's documented raw output format
(DeepSeek V3.2 DSML and the V3/V3.1 token form, Qwen/Hermes tool_call tags and
the Qwen3-Coder XML body, Mistral [TOOL_CALLS] in both its JSON-list and
name[ARGS] forms, Llama 3 python_tag), plus the incident that motivated the
module: a DeepSeek flash model answering a tool request with DSML in the text.
"""

from __future__ import annotations

import json

import pytest

from llmproxy import toolcall_repair as t

TOOLS = {
    "bash": {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
        "required": ["command"],
    },
    "read": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["path"],
    },
}

# Real-shaped DeepSeek V3.2 DSML capture (fullwidth bars, as the model emits).
DSML_CAPTURE = (
    "I'll check the directory first.\n\n"
    "<｜DSML｜function_calls>\n"
    "<｜DSML｜invoke name=\"bash\">\n"
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls -la /tmp</｜DSML｜parameter>\n"
    "<｜DSML｜parameter name=\"timeout\" string=\"false\">30</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n"
    "<｜DSML｜invoke name=\"read\">\n"
    "<｜DSML｜parameter name=\"path\" string=\"true\">README.md</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n"
    "</｜DSML｜function_calls>"
)


def _args(call):
    return json.loads(call["function"]["arguments"])


# ── declared tools ──────────────────────────────────────────────────────────

def test_declared_tools_shapes():
    payload = {"tools": [
        {"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}},
        {"type": "function", "name": "b", "parameters": {"required": ["x"]}},
        {"name": "c", "input_schema": {"type": "object"}},
        {"type": "web_search"},
        "junk",
    ]}
    tools = t.declared_tools(payload)
    assert set(tools) == {"a", "b", "c"}
    assert tools["b"] == {"required": ["x"]}
    assert t.declared_tools({}) == {}
    assert t.declared_tools(None) == {}


# ── adapters ────────────────────────────────────────────────────────────────

def test_dsml_capture():
    text, calls, fams = t.extract_tool_calls(DSML_CAPTURE, TOOLS)
    assert fams == ["dsml"]
    assert text.strip() == "I'll check the directory first."
    assert [c["function"]["name"] for c in calls] == ["bash", "read"]
    assert _args(calls[0]) == {"command": "ls -la /tmp", "timeout": 30}
    assert _args(calls[1]) == {"path": "README.md"}
    assert all(c["id"].startswith("call_") and c["type"] == "function" for c in calls)


def test_dsml_ascii_bars():
    ascii_form = DSML_CAPTURE.replace("｜", "|")
    _text, calls, _ = t.extract_tool_calls(ascii_form, TOOLS)
    assert [c["function"]["name"] for c in calls] == ["bash", "read"]


def test_dsml_schema_typed_value_without_string_attr():
    text = (
        '<｜DSML｜function_calls><｜DSML｜invoke name="read">'
        '<｜DSML｜parameter name="path">a.txt</｜DSML｜parameter>'
        '<｜DSML｜parameter name="limit">5</｜DSML｜parameter>'
        "</｜DSML｜invoke></｜DSML｜function_calls>"
    )
    _t, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert _args(calls[0]) == {"path": "a.txt", "limit": 5}


def test_dsml_undeclared_tool_left_alone():
    text = DSML_CAPTURE.replace('name="read"', 'name="rm_everything"')
    out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert calls == [] and out == text


def test_deepseek_v3_tokens():
    text = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>bash\n"
        '```json\n{"command": "pwd"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )
    out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["deepseek"] and out == ""
    assert _args(calls[0]) == {"command": "pwd"}


def test_deepseek_v31_tokens_two_calls():
    text = (
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>bash<｜tool▁sep｜>{"command": "pwd"}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>read<｜tool▁sep｜>{"path": "x"}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )
    _out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert [c["function"]["name"] for c in calls] == ["bash", "read"]


def test_qwen_hermes_json():
    text = 'Sure.\n<tool_call>\n{"name": "read", "arguments": {"path": "a"}}\n</tool_call>'
    out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["qwen"] and out.strip() == "Sure."
    assert _args(calls[0]) == {"path": "a"}


def test_qwen_multiple_blocks():
    text = (
        '<tool_call>{"name": "read", "arguments": {"path": "a"}}</tool_call>\n'
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
    )
    _out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert [c["function"]["name"] for c in calls] == ["read", "bash"]


def test_qwen3_coder_xml():
    text = (
        "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=timeout>\n10\n</parameter>\n</function>\n</tool_call>"
    )
    _out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert _args(calls[0]) == {"command": "ls -la", "timeout": 10}


def test_mistral_json_list():
    text = '[TOOL_CALLS][{"name": "bash", "arguments": {"command": "x"}}, {"name": "read", "arguments": {"path": "y"}}]'
    _out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["mistral"]
    assert [c["function"]["name"] for c in calls] == ["bash", "read"]


def test_mistral_named_args_form():
    text = '[TOOL_CALLS]bash[ARGS]{"command": "x"}[TOOL_CALLS]read[CALL_ID]abc123def[ARGS]{"path": "y"}'
    _out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert [_args(c) for c in calls] == [{"command": "x"}, {"path": "y"}]


def test_llama_python_tag():
    text = '<|python_tag|>{"name": "bash", "parameters": {"command": "x"}}<|eom_id|>'
    out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["llama"] and out == ""
    assert _args(calls[0]) == {"command": "x"}


def test_llama_python_tag_code_is_not_a_call():
    text = '<|python_tag|>brave_search.call(query="weather")<|eom_id|>'
    out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert calls == [] and out == text


def test_fenced_json_whole_message_is_a_call():
    text = '```json\n{"name": "bash", "arguments": {"command": "make"}}\n```\n'
    out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["fence"] and out == ""
    assert _args(calls[0]) == {"command": "make"}


def test_fenced_json_after_prose_is_an_example():
    # Review finding (codex 2): a fence after prose is an example, not a call.
    for prefix in ("Running:\n", "Example:\n", "You could call:\n"):
        text = prefix + '```json\n{"name": "bash", "arguments": {"command": "make"}}\n```\n'
        out, calls, _ = t.extract_tool_calls(text, TOOLS)
        assert calls == [] and out == text


def test_bare_json_whole_message():
    text = '  {"name": "read", "arguments": "{\\"path\\": \\"q\\"}"}  '
    out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["json"] and out == ""
    assert _args(calls[0]) == {"path": "q"}


# ── prose false positives ───────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Models such as Qwen wrap calls in <tool_call> tags; Mistral uses [TOOL_CALLS].",
    'Here is some config:\n```json\n{"name": "bash", "version": 2}\n```',
    'Example data:\n```json\n{"name": "unknown_tool", "arguments": {}}\n```',
    '```python\nprint({"name": "bash", "arguments": {"command": "x"}})\n```',
    '{"name": "bash"} is how you would write it, followed by prose.',
    "The <|python_tag|> token starts a Llama tool call.",
    'A JSON reply: {"answer": 42}',
    "DeepSeek uses <｜DSML｜function_calls> but this sentence is not one.",
])
def test_prose_is_left_alone(text):
    out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert calls == []
    assert out == text


def test_no_tools_means_no_rewrite():
    out, calls, _ = t.extract_tool_calls(DSML_CAPTURE, {})
    assert calls == [] and out == DSML_CAPTURE


# ── argument repair ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected,changed", [
    ({"command": "ls"}, {"command": "ls"}, True),
    ('"{\\"command\\": \\"ls\\"}"', {"command": "ls"}, True),
    ('{"command": "ls"} <|eot_id|>', {"command": "ls"}, True),
    ('```json\n{"command": "ls"}\n```', {"command": "ls"}, True),
    ("", {}, True),
    (None, {}, True),
    ('{"command": "ls"}', {"command": "ls"}, False),
])
def test_repair_arguments(raw, expected, changed):
    fixed, did = t.repair_arguments(raw)
    assert json.loads(fixed) == expected
    assert did is changed


def test_repair_arguments_unrecoverable_left_alone():
    assert t.repair_arguments("not json at all") == ("not json at all", False)


def test_normalize_completion_dsml_and_args():
    data = {"choices": [{"index": 0, "finish_reason": "stop", "message": {
        "role": "assistant", "content": DSML_CAPTURE,
    }}]}
    notes = t.normalize_completion(data, TOOLS)
    msg = data["choices"][0]["message"]
    assert "markup:dsml" in notes
    assert msg["content"] == "I'll check the directory first."
    assert len(msg["tool_calls"]) == 2
    assert data["choices"][0]["finish_reason"] == "tool_calls"

    data2 = {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "bash", "arguments": {"command": "ls"}}},
    ]}}]}
    assert t.normalize_completion(data2, TOOLS) == ["arguments_repaired", "id_filled", "type_filled"]
    call = data2["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["arguments"] == '{"command": "ls"}'
    assert call["id"] and call["type"] == "function"


def test_normalize_completion_plain_text_untouched():
    data = {"choices": [{"message": {"content": "Just an answer."}, "finish_reason": "stop"}]}
    before = json.dumps(data)
    assert t.normalize_completion(data, TOOLS) == []
    assert json.dumps(data) == before


# ── validator ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,args,problem", [
    ("bash", '{"command": "ls"}', None),
    ("bash", "{}", "missing required argument 'command'"),
    ("bash", "", "missing required argument 'command'"),
    ("bash", '{"command": 5}', "'command' must be string"),
    ("bash", '{"command": "ls", "timeout": true}', "'timeout' must be integer"),
    ("bash", "not json", "not valid JSON"),
    ("bash", "[1]", "not a JSON object"),
    ("nope", "{}", "not declared"),
    ("", "{}", "no function name"),
])
def test_validate_call(name, args, problem):
    got = t.validate_call(name, args, TOOLS)
    if problem is None:
        assert got is None
    else:
        assert problem in got


def test_validate_call_union_type_and_no_schema():
    tools = {"f": {"properties": {"x": {"type": ["string", "null"]}}}, "g": {}}
    assert t.validate_call("f", '{"x": null}', tools) is None
    assert t.validate_call("g", "{}", tools) is None


def test_validate_completion_flags_empty_bash():
    data = {"choices": [{"message": {"tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
    ]}}]}
    problems = t.validate_completion(data, TOOLS)
    assert problems == ["bash: missing required argument 'command'"]


# ── streaming ───────────────────────────────────────────────────────────────

def _chunk(content=None, finish=None, tool_calls=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _run(pieces, tools=TOOLS, finish="stop"):
    rw = t.ToolCallStreamRewriter(tools)
    out = []
    for p in pieces:
        got, _ = rw.feed(_chunk(p))
        out.extend(got)
    got, _ = rw.feed(_chunk(finish=finish))
    out.extend(got)
    got, _ = rw.feed(None)
    out.extend(got)
    return out, rw


def _content(out):
    return "".join(
        (c["choices"][0]["delta"].get("content") or "")
        for c in out if isinstance(c, dict) and c.get("choices")
    )


def _calls(out):
    calls = []
    for c in out:
        if isinstance(c, dict) and c.get("choices"):
            calls.extend(c["choices"][0]["delta"].get("tool_calls") or [])
    return calls


def _finish(out):
    return [c["choices"][0]["finish_reason"] for c in out
            if isinstance(c, dict) and c.get("choices") and c["choices"][0].get("finish_reason")]


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 13, 64])
def test_stream_dsml_split_at_every_size(size):
    pieces = [DSML_CAPTURE[i:i + size] for i in range(0, len(DSML_CAPTURE), size)]
    out, rw = _run(pieces)
    assert _content(out).strip() == "I'll check the directory first."
    calls = _calls(out)
    assert [c["function"]["name"] for c in calls] == ["bash", "read"]
    assert [c["index"] for c in calls] == [0, 1]
    assert _finish(out) == ["tool_calls"]
    assert out[-1] is None
    assert rw.problems() == []


@pytest.mark.parametrize("text", [
    "Models such as Qwen wrap calls in <tool_call> tags; Mistral uses [TOOL_CALLS].",
    "Plain answer with a < sign and ``` fences ``` inline.",
    'Config:\n```json\n{"name": "bash", "version": 2}\n```\nDone.',
])
@pytest.mark.parametrize("size", [1, 4, 1000])
def test_stream_prose_passes_through(text, size):
    pieces = [text[i:i + size] for i in range(0, len(text), size)]
    out, rw = _run(pieces)
    assert _content(out) == text
    assert _calls(out) == []
    assert _finish(out) == ["stop"]
    assert rw.calls() == []


def test_stream_plain_text_is_not_delayed():
    rw = t.ToolCallStreamRewriter(TOOLS)
    got, changed = rw.feed(_chunk("Hello there"))
    assert not changed and got[0]["choices"][0]["delta"]["content"] == "Hello there"
    # A chunk ending in a possible marker prefix holds only that prefix.
    got, changed = rw.feed(_chunk(" see <"))
    assert changed and got[0]["choices"][0]["delta"]["content"] == " see "
    got, _ = rw.feed(_chunk("b>bold"))
    assert got[0]["choices"][0]["delta"]["content"] == "<b>bold"


def test_stream_native_tool_calls_untouched_and_validated():
    rw = t.ToolCallStreamRewriter(TOOLS)
    frames = [
        _chunk(tool_calls=[{"index": 0, "id": "x", "function": {"name": "bash", "arguments": ""}}]),
        _chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"comm'}}]),
        _chunk(tool_calls=[{"index": 0, "function": {"arguments": 'and": "ls"}'}}]),
    ]
    for f in frames:
        got, changed = rw.feed(f)
        assert not changed and got == [f]
    assert rw.calls() == [("bash", '{"command": "ls"}')]
    assert rw.problems() == []


def test_stream_empty_native_arguments_flagged():
    rw = t.ToolCallStreamRewriter(TOOLS)
    rw.feed(_chunk(tool_calls=[{"index": 0, "id": "x", "function": {"name": "bash", "arguments": "{}"}}]))
    rw.feed(_chunk(finish="tool_calls"))
    assert rw.problems() == ["bash: missing required argument 'command'"]


def test_stream_bare_json_held_to_end():
    body = '{"name": "bash", "arguments": {"command": "ls"}}'
    out, _ = _run([body[:10], body[10:]])
    assert _content(out) == ""
    assert [c["function"]["name"] for c in _calls(out)] == ["bash"]
    assert _finish(out) == ["tool_calls"]


def test_stream_bare_json_that_is_data_is_released():
    body = '{"answer": 42}'
    out, _ = _run([body[:5], body[5:]])
    assert _content(out) == body
    assert _calls(out) == []


def test_stream_close_without_done_flushes():
    rw = t.ToolCallStreamRewriter(TOOLS)
    rw.feed(_chunk("text <tool_call>"))
    flushed = rw.close()
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in flushed) == "<tool_call>"


def test_rewrite_sse_stream_bytes_identity_for_plain_text():
    frames = [
        b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    out = b"".join(t.rewrite_sse_stream(iter(frames), t.ToolCallStreamRewriter(TOOLS)))
    assert out == b"".join(frames)


def test_rewrite_sse_stream_dsml_split_mid_event():
    events = []
    for piece in [DSML_CAPTURE[i:i + 9] for i in range(0, len(DSML_CAPTURE), 9)]:
        events.append(b"data: " + json.dumps(_chunk(piece), ensure_ascii=False).encode() + b"\n\n")
    events.append(b"data: " + json.dumps(_chunk(finish="stop")).encode() + b"\n\n")
    events.append(b"data: [DONE]\n\n")
    raw = b"".join(events)
    # Re-split the byte stream at awkward places, including inside a UTF-8 bar.
    pieces = [raw[i:i + 17] for i in range(0, len(raw), 17)]
    rw = t.ToolCallStreamRewriter(TOOLS)
    out = b"".join(t.rewrite_sse_stream(iter(pieces), rw))
    chunks = [json.loads(line[6:]) for line in out.split(b"\n\n")
              if line.startswith(b"data: {")]
    assert [c["function"]["name"] for c in _calls(chunks)] == ["bash", "read"]
    assert "DSML" not in _content(chunks)
    assert out.rstrip().endswith(b"data: [DONE]")


# ── health ──────────────────────────────────────────────────────────────────

def test_health_threshold_in_window():
    h = t.ToolCallHealth()
    assert h.note_invalid("k", 3, 60, now=0) is False
    assert h.note_invalid("k", 3, 60, now=10) is False
    assert h.note_invalid("k", 3, 60, now=20) is True
    # Cleared after demoting, so the next burst starts over.
    assert h.count("k", 60, now=20) == 0
    # Old failures age out of the window.
    h.note_invalid("j", 2, 60, now=0)
    assert h.note_invalid("j", 2, 60, now=100) is False


# ── review fix round 1 (PR #193): codex and agy findings ───────────────────

TOOLS_STATUS = {**TOOLS, "status": {"type": "object", "properties": {}}}


@pytest.mark.parametrize("text", [
    # codex 2: an object with a "function" object and other keys is data
    '{"description": "example", "function": {"name": "bash", "arguments": {}}}',
    # codex 2: outer type that is not a call type, no argument key
    '{"name": "bash", "id": "42", "type": "record"}',
    # agy 3: ordinary data objects naming a declared tool
    '{"id": 1, "name": "read", "type": "permission"}',
    '{"name": "status"}',
    '[{"id": 1, "name": "status"}, {"id": 2, "name": "read"}]',
    # a non-object function is never unwrapped
    '{"function": "bash", "arguments": {}}',
    # two argument keys is ambiguous
    '{"name": "bash", "arguments": {}, "input": {}}',
])
def test_call_envelope_is_strict(text):
    out, calls, _ = t.extract_tool_calls(text, TOOLS_STATUS)
    assert calls == [] and out == text
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}]}
    assert t.normalize_completion(data, TOOLS_STATUS) == []
    assert data["choices"][0]["message"]["content"] == text


@pytest.mark.parametrize("text, name, args", [
    ('{"type": "function", "function": {"name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"}}',
     "bash", {"command": "ls"}),
    ('{"type": "function", "function": {"name": "status"}}', "status", {}),
    ('{"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "ls"}}',
     "bash", {"command": "ls"}),
    ('{"name": "status", "arguments": {}}', "status", {}),
])
def test_call_envelope_accepts_real_calls(text, name, args):
    _out, calls, _ = t.extract_tool_calls(text, TOOLS_STATUS)
    assert [c["function"]["name"] for c in calls] == [name]
    assert _args(calls[0]) == args


def test_stream_fenced_example_after_prose_passes_through():
    text = 'Example:\n```json\n{"name": "bash", "arguments": {"command": "ls"}}\n```\n'
    for size in (1, 5, 1000):
        out, rw = _run([text[i:i + size] for i in range(0, len(text), size)])
        assert _content(out) == text
        assert _calls(out) == [] and rw.calls() == []


def test_stream_fenced_whole_message_is_a_call():
    text = '```json\n{"name": "bash", "arguments": {"command": "ls"}}\n```'
    for size in (1, 4, 1000):
        out, _rw = _run([text[i:i + size] for i in range(0, len(text), size)])
        assert _content(out) == ""
        assert [c["function"]["name"] for c in _calls(out)] == ["bash"]
        assert _finish(out) == ["tool_calls"]


# codex 1: tool_choice

def test_recovery_tools_honors_tool_choice():
    assert t.recovery_tools({"tool_choice": "none"}, TOOLS) == {}
    assert t.recovery_tools({"tool_choice": {"type": "none"}}, TOOLS) == {}
    assert set(t.recovery_tools({}, TOOLS)) == {"bash", "read"}
    assert set(t.recovery_tools({"tool_choice": "auto"}, TOOLS)) == {"bash", "read"}
    assert set(t.recovery_tools({"tool_choice": "required"}, TOOLS)) == {"bash", "read"}
    named = {"tool_choice": {"type": "function", "function": {"name": "read"}}}
    assert set(t.recovery_tools(named, TOOLS)) == {"read"}
    assert set(t.recovery_tools({"tool_choice": {"type": "tool", "name": "bash"}}, TOOLS)) == {"bash"}
    assert set(t.recovery_tools({"tool_choice": {"type": "function", "name": "bash"}}, TOOLS)) == {"bash"}
    assert t.recovery_tools({"tool_choice": {"type": "function", "function": {"name": "nope"}}}, TOOLS) == {}


def test_recovery_tools_on_dialect_canonical_requests():
    from llmproxy.dialects import get_inbound

    anth = get_inbound("anthropic").to_canonical_request({
        "model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "bash", "input_schema": TOOLS["bash"]},
                  {"name": "read", "input_schema": TOOLS["read"]}],
        "tool_choice": {"type": "tool", "name": "read"},
    })
    declared = t.declared_tools(anth)
    assert set(t.recovery_tools(anth, declared)) == {"read"}
    resp = get_inbound("responses").to_canonical_request({
        "model": "m", "input": "hi",
        "tools": [{"type": "function", "name": "bash", "parameters": TOOLS["bash"]}],
        "tool_choice": "none",
    })
    assert t.recovery_tools(resp, t.declared_tools(resp)) == {}


def test_normalize_respects_recovery_tools():
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": DSML_CAPTURE},
                         "finish_reason": "stop"}]}
    assert t.normalize_completion(data, TOOLS, {}) == []
    assert data["choices"][0]["message"]["content"] == DSML_CAPTURE
    # A named choice of "read" recovers nothing from markup that also calls bash.
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": DSML_CAPTURE},
                         "finish_reason": "stop"}]}
    t.normalize_completion(data, TOOLS, {"read": TOOLS["read"]})
    assert "tool_calls" not in data["choices"][0]["message"]


def test_stream_respects_recovery_tools():
    rw = t.ToolCallStreamRewriter(TOOLS, recover_tools={})
    got, changed = rw.feed(_chunk(DSML_CAPTURE))
    assert not changed and got[0]["choices"][0]["delta"]["content"] == DSML_CAPTURE
    rw.feed(_chunk(finish="stop"))
    assert rw.calls() == []


# codex 3: native versus textual copies, stable indexes

def test_normalize_drops_textual_echo_of_native_call():
    native = {"id": "n1", "type": "function",
              "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    text = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": text,
                                                 "tool_calls": [native]},
                         "finish_reason": "tool_calls"}]}
    notes = t.normalize_completion(data, TOOLS)
    msg = data["choices"][0]["message"]
    assert "markup_duplicate_dropped" in notes
    assert [c["id"] for c in msg["tool_calls"]] == ["n1"]
    assert msg["content"] is None


def test_stream_textual_echo_of_native_call_dropped():
    rw = t.ToolCallStreamRewriter(TOOLS)
    out = []
    out += rw.feed(_chunk(tool_calls=[{"index": 0, "id": "n1", "type": "function",
                                       "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]))[0]
    out += rw.feed(_chunk('<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'))[0]
    out += rw.feed(_chunk(finish="tool_calls"))[0]
    calls = _calls(out)
    assert [c.get("id") for c in calls if c.get("id")] == ["n1"]
    assert rw.duplicates_dropped == 1
    assert rw.problems() == []


def test_stream_markup_then_native_get_distinct_indexes():
    # codex 3: a markup call first, then a native delta at its own index 0.
    rw = t.ToolCallStreamRewriter(TOOLS)
    out = []
    out += rw.feed(_chunk('<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'))[0]
    out += rw.feed(_chunk(tool_calls=[{"index": 0, "id": "n1", "type": "function",
                                       "function": {"name": "read", "arguments": ""}}]))[0]
    out += rw.feed(_chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"path": "a"}'}}]))[0]
    out += rw.feed(_chunk(finish="tool_calls"))[0]
    by_index: dict = {}
    for c in _calls(out):
        entry = by_index.setdefault(c["index"], {"ids": set(), "name": "", "args": ""})
        if c.get("id"):
            entry["ids"].add(c["id"])
        fn = c.get("function") or {}
        entry["name"] = fn.get("name") or entry["name"]
        entry["args"] += fn.get("arguments") or ""
    assert sorted(by_index) == [0, 1]
    assert all(len(e["ids"]) == 1 for e in by_index.values())
    assert {e["name"]: json.loads(e["args"]) for e in by_index.values()} == {
        "read": {"path": "a"}, "bash": {"command": "ls"}}
    assert rw.problems() == []


def test_stream_native_index_remapped_after_synthesized_slot():
    # A synthesized call is emitted at finish; a native call arriving later
    # (another choice finish ordering) must never share its index.
    rw = t.ToolCallStreamRewriter(TOOLS)
    st = rw._state(0)
    st.native[0] = ["bash", "{}"]  # a slot already used on the wire
    tc = {"index": 0, "id": "n", "function": {"name": "read", "arguments": '{"path": "a"}'}}
    assert rw._native_delta(st, tc) is True
    assert tc["index"] == 1


# codex 8: malformed native envelopes, id/type fill, streamed fragments

def test_validate_non_object_function():
    data = {"choices": [{"index": 0, "message": {"role": "assistant",
                                                 "tool_calls": [{"id": "c", "function": "bash"}]}}]}
    assert t.validate_completion(data, TOOLS) == ["tool call has no function object"]
    assert t.normalize_completion(data, TOOLS) == []


def test_normalize_counts_id_and_type_fill():
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [
        {"function": {"name": "bash", "arguments": '{"command": "ls"}'}}]}}]}
    notes = t.normalize_completion(data, TOOLS)
    call = data["choices"][0]["message"]["tool_calls"][0]
    assert notes == ["id_filled", "type_filled"]
    assert call["id"].startswith("call_") and call["type"] == "function"


def test_stream_non_object_function_is_a_problem():
    rw = t.ToolCallStreamRewriter(TOOLS)
    rw.feed(_chunk(tool_calls=[{"index": 0, "id": "c", "function": "bash"}]))
    assert "tool call has no function object" in rw.problems()


@pytest.mark.parametrize("fragments, expected", [
    (['"{\\"command\\": ', '\\"ls\\"}"'], {"command": "ls"}),        # double-encoded
    (['{"command": "ls"}', ' trailing words'], {"command": "ls"}),     # trailing junk
])
def test_stream_native_fragments_repaired_when_consolidated(fragments, expected):
    frames = [_chunk(tool_calls=[{"index": 0, "id": "c", "type": "function",
                                  "function": {"name": "bash", "arguments": ""}}])]
    frames += [_chunk(tool_calls=[{"index": 0, "function": {"arguments": f}}]) for f in fragments]
    frames += [_chunk(finish="tool_calls")]
    first = t.ToolCallStreamRewriter(TOOLS)
    for f in json.loads(json.dumps(frames)):
        first.feed(f)
    first.feed(None)
    assert first.problems() != []          # raw fragments are invalid
    assert first.native_needs_repair()
    assert first.problems(repaired=True) == []
    rw = t.ToolCallStreamRewriter(TOOLS, consolidate_native=True)
    out = []
    for f in json.loads(json.dumps(frames)):
        out += rw.feed(f)[0]
    out += rw.feed(None)[0]
    args = "".join((c.get("function") or {}).get("arguments") or "" for c in _calls(out))
    assert json.loads(args) == expected
    assert _finish(out) == ["tool_calls"]
    assert rw.problems(repaired=True) == []


def test_stream_dict_arguments_serialized_in_place():
    # agy 7: a dict argument is serialized in the delta itself.
    rw = t.ToolCallStreamRewriter(TOOLS)
    frame = _chunk(tool_calls=[{"index": 0, "id": "c", "type": "function",
                                "function": {"name": "bash", "arguments": {"command": "ls"}}}])
    got, changed = rw.feed(frame)
    assert changed
    fn = got[0]["choices"][0]["delta"]["tool_calls"][0]["function"]
    assert isinstance(fn["arguments"], str) and json.loads(fn["arguments"]) == {"command": "ls"}
    assert rw.problems() == []


def test_validate_only_rewriter_changes_nothing():
    rw = t.ToolCallStreamRewriter(TOOLS, repair=False)
    frame = _chunk(DSML_CAPTURE)
    got, changed = rw.feed(frame)
    assert not changed and got == [frame]
    frame = _chunk(tool_calls=[{"index": 0, "id": "c", "function": {"name": "bash", "arguments": {}}}])
    got, changed = rw.feed(frame)
    assert not changed and got[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == {}
    assert rw.problems() == ["bash: missing required argument 'command'"]


# codex 9 / agy 7: structural coverage of markup

def test_qwen_truncated_parameter_left_as_text():
    text = "<tool_call><function=read><parameter=path>a</parameter><parameter=limit>10</function></tool_call>"
    out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert calls == [] and out == text


def test_qwen_multiple_functions_in_one_tag():
    text = ("<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n"
            "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>")
    _out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert [(c["function"]["name"], _args(c)) for c in calls] == [
        ("read", {"path": "a"}), ("bash", {"command": "ls"})]


def test_dsml_unmatched_content_beside_parameter_left_as_text():
    text = (
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"read\">\n"
        "<｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"limit\" string=\"false\">10\n"
        "</｜DSML｜invoke>\n</｜DSML｜function_calls>"
    )
    out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert calls == [] and out == text


def test_dsml_without_closing_tag_keeps_trailing_prose():
    text = (
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\nThat lists the files."
    )
    out, calls, _ = t.extract_tool_calls(text, TOOLS)
    assert _args(calls[0]) == {"command": "ls"}
    assert out.strip() == "That lists the files."


# codex 10: bare arrays behave the same streamed and not

@pytest.mark.parametrize("body", [
    '[{"name": "bash", "arguments": {"command": "ls"}}]',
    '  {"name": "bash", "arguments": {"command": "ls"}}',
])
def test_stream_and_nonstream_agree_on_bare_json(body):
    _out, calls, _ = t.extract_tool_calls(body, TOOLS)
    assert [c["function"]["name"] for c in calls] == ["bash"]
    for size in (1, 3, 1000):
        out, _rw = _run([body[i:i + size] for i in range(0, len(body), size)])
        assert [c["function"]["name"] for c in _calls(out)] == ["bash"]
        assert _content(out).strip() == ""


@pytest.mark.parametrize("text, kind", [
    ("{", "json"), ('[{"a"', "json"), ("[", "undecided"), ("[1, 2]", "other"),
    ("[TOOL_CALLS]", "other"), ("`", "undecided"), ("```js", "undecided"),
    ("```json\n", "undecided"), ("```json\n{", "json"), ("```python\n", "other"),
    ("```\ndef f", "other"), ("  ", "undecided"), ("Hello", "other"),
])
def test_opening_kind(text, kind):
    assert t.opening_kind(text) == kind


# codex 12: non-standard JSON numbers

@pytest.mark.parametrize("args", ['{"path": "a", "limit": NaN}', '{"path": "a", "limit": Infinity}',
                                  '{"path": "a", "limit": -Infinity}'])
def test_validator_rejects_nonstandard_constants(args):
    assert t.validate_call("read", args, TOOLS) == "read: arguments are not valid JSON"


def test_validator_rejects_nonfinite_dict_values():
    assert t.validate_call("read", {"path": "a", "limit": float("nan")}, TOOLS) == (
        "read: arguments are not valid JSON")


# ── review fix round 2 (PR #193): codex findings 6 to 8 ────────────────────

SCHEMA_TEXT = '{"type": ["string", "null"], "description": "an optional name"}'


def test_call_envelope_ignores_unhashable_type():
    # codex2 6: a list-valued "type" (JSON Schema) is data, never a TypeError.
    assert t._call_from_obj({"type": ["string", "null"]}, TOOLS) is None
    assert t.extract_tool_calls(SCHEMA_TEXT, TOOLS) == (SCHEMA_TEXT, [], [])


@pytest.mark.parametrize("size", [1, 7, 200])
def test_stream_json_schema_answer_preserved(size):
    pieces = [SCHEMA_TEXT[i:i + size] for i in range(0, len(SCHEMA_TEXT), size)]
    out, _rw = _run(pieces)
    assert _content(out) == SCHEMA_TEXT
    assert _calls(out) == []


def test_stream_parser_error_keeps_held_text(monkeypatch):
    # codex2 6: a parser that raises must not lose text already held back.
    def boom(*a, **k):
        raise TypeError("parser bug")

    monkeypatch.setattr(t, "extract_tool_calls", boom)
    monkeypatch.setattr(t, "_scan", boom)
    text = '{"name": "bash", "arguments": {"command": "ls"}}'
    out, _rw = _run([text[:10], text[10:]])
    assert _content(out) == text


def test_normalize_malformed_native_name_does_not_raise():
    # codex2 7: a non-string native name is reported, not a crash.
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": None,
                                                 "tool_calls": [{"id": "a", "type": "function",
                                                                 "function": {"name": [], "arguments": "{}"}}]},
                         "finish_reason": "tool_calls"}]}
    t.normalize_completion(data, TOOLS)
    assert t.validate_completion(data, TOOLS) == ["tool call has no function name"]


OPTIONAL_ONLY = {"opt": {"type": "object", "properties": {"x": {"type": "string"}}}}


@pytest.mark.parametrize("raw", [[1, 2], 5, True, 1.5])
def test_validate_rejects_non_object_raw_arguments(raw):
    # codex2 7: a raw array, number or Boolean is malformed, not "no arguments".
    assert t.validate_call("opt", raw, OPTIONAL_ONLY) == "opt: arguments are not a JSON object"


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_validate_absent_arguments_still_empty_object(raw):
    assert t.validate_call("opt", raw, OPTIONAL_ONLY) is None


def test_normalize_dedup_sets_tool_calls_finish():
    # codex2 8: native call + exact textual echo, upstream said "stop".
    native = {"id": "n1", "type": "function",
              "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    text = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": text,
                                                 "tool_calls": [native]},
                         "finish_reason": "stop"}]}
    t.normalize_completion(data, TOOLS)
    assert len(data["choices"][0]["message"]["tool_calls"]) == 1
    assert data["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_dedup_sets_tool_calls_finish():
    rw = t.ToolCallStreamRewriter(TOOLS)
    out = []
    out += rw.feed(_chunk(tool_calls=[{"index": 0, "id": "n1", "type": "function",
                                       "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]))[0]
    out += rw.feed(_chunk('<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'))[0]
    out += rw.feed(_chunk(finish="stop"))[0]
    assert rw.duplicates_dropped == 1
    assert _finish(out) == ["tool_calls"]


# ── review fix round 3 (PR #193): a truncated parameter never swallows the next ──

GEO = {
    "weather": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
        "required": ["city"],
    },
}

# The closing tag of the first parameter is missing; the second is complete.
DSML_TRUNCATED_PARAM = (
    '<｜DSML｜function_calls><｜DSML｜invoke name="weather">'
    '<｜DSML｜parameter name="city" string="true">Oslo'
    '<｜DSML｜parameter name="country" string="true">Norway</｜DSML｜parameter>'
    "</｜DSML｜invoke></｜DSML｜function_calls>"
)
QWEN_TRUNCATED_PARAM = (
    "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n"
    "<parameter=country>\nNorway\n</parameter>\n</function>\n</tool_call>"
)


@pytest.mark.parametrize("text", [DSML_TRUNCATED_PARAM, QWEN_TRUNCATED_PARAM])
def test_truncated_parameter_does_not_swallow_next(text):
    out, calls, _fams = t.extract_tool_calls(text, GEO)
    assert calls == []
    assert out == text


@pytest.mark.parametrize("text", [DSML_TRUNCATED_PARAM, QWEN_TRUNCATED_PARAM])
@pytest.mark.parametrize("size", [1, 3, 7, 64, 10_000])
def test_stream_truncated_parameter_keeps_text(text, size):
    pieces = [text[i:i + size] for i in range(0, len(text), size)]
    out, _rw = _run(pieces, tools=GEO)
    assert _calls(out) == []
    assert _content(out) == text


@pytest.mark.parametrize("text", [
    DSML_TRUNCATED_PARAM.replace("Oslo", "Oslo</｜DSML｜parameter>"),
    QWEN_TRUNCATED_PARAM.replace("Oslo\n", "Oslo\n</parameter>\n"),
])
def test_complete_parameters_still_parse(text):
    _out, calls, _fams = t.extract_tool_calls(text, GEO)
    assert [_args(c) for c in calls] == [{"city": "Oslo", "country": "Norway"}]


def test_qwen_value_mentioning_parameter_tag_inline_still_parses():
    text = (
        "<tool_call>\n<function=bash>\n<parameter=command>\n"
        "grep -n '<parameter=' notes.txt\n</parameter>\n</function>\n</tool_call>"
    )
    _out, calls, _fams = t.extract_tool_calls(text, TOOLS)
    assert [_args(c) for c in calls] == [{"command": "grep -n '<parameter=' notes.txt"}]


# ── review fix round 4 (PR #193): compact Qwen markup with a missing closing tag ──

# Compact form (no newlines): the city parameter lost its closing tag, so the
# non-greedy match would make "Oslo<parameter=country>Norway" the city value.
QWEN_COMPACT_TRUNCATED = (
    "<tool_call><function=weather><parameter=city>Oslo"
    "<parameter=country>Norway</parameter></function></tool_call>"
)


def test_qwen_compact_truncated_parameter_keeps_text():
    out, calls, _fams = t.extract_tool_calls(QWEN_COMPACT_TRUNCATED, GEO)
    assert calls == []
    assert out == QWEN_COMPACT_TRUNCATED


@pytest.mark.parametrize("size", [1, 2, 5, 11, 64, 10_000])
def test_stream_qwen_compact_truncated_parameter_keeps_text(size):
    text = QWEN_COMPACT_TRUNCATED
    pieces = [text[i:i + size] for i in range(0, len(text), size)]
    out, _rw = _run(pieces, tools=GEO)
    assert _calls(out) == []
    assert _content(out) == text


def test_qwen_compact_complete_parameters_parse():
    text = QWEN_COMPACT_TRUNCATED.replace("Oslo", "Oslo</parameter>")
    _out, calls, _fams = t.extract_tool_calls(text, GEO)
    assert [_args(c) for c in calls] == [{"city": "Oslo", "country": "Norway"}]


def test_qwen_compact_many_parameters_builds_name_sets_once(monkeypatch):
    # The declared and given name sets are built once per function call, not
    # once per parameter: 8,000 parameters used to take seconds (quadratic).
    n = 8000
    tools = {"big": {"properties": {f"p{i}": {"type": "string"} for i in range(n)}}}
    body = "".join(f"<parameter=p{i}>v{i}</parameter>" for i in range(n))
    text = f"<tool_call><function=big>{body}</function></tool_call>"
    calls_to = []
    real = t._qwen_sibling_names

    def counting(schema, params):
        calls_to.append(1)
        return real(schema, params)

    monkeypatch.setattr(t, "_qwen_sibling_names", counting)
    _out, calls, _fams = t.extract_tool_calls(text, tools)
    assert len(calls) == 1
    assert len(_args(calls[0])) == n
    assert len(calls_to) == 1


QWEN_LITERAL_MENTIONS = [
    # an undeclared parameter name is not a sibling: the value just mentions it
    ("<tool_call><function=weather><parameter=city>Oslo, see <parameter=zone> notes"
     "</parameter></function></tool_call>",
     {"city": "Oslo, see <parameter=zone> notes"}),
    # a quoted tag is a literal mention, even for a declared name
    ("<tool_call><function=weather><parameter=city>the tag '<parameter=country>' is literal"
     "</parameter><parameter=country>Norway</parameter></function></tool_call>",
     {"city": "the tag '<parameter=country>' is literal", "country": "Norway"}),
    ("<tool_call><function=weather><parameter=city>use `<parameter=country>` here"
     "</parameter></function></tool_call>",
     {"city": "use `<parameter=country>` here"}),
    # the named parameter is also given on its own, so the mention swallowed nothing
    ("<tool_call><function=weather><parameter=city>Oslo <parameter=country> text"
     "</parameter><parameter=country>Norway</parameter></function></tool_call>",
     {"city": "Oslo <parameter=country> text", "country": "Norway"}),
    # bash: a command that greps for the tag of an undeclared name
    ("<tool_call><function=bash><parameter=command>grep -n <parameter=path> notes.txt"
     "</parameter></function></tool_call>",
     {"command": "grep -n <parameter=path> notes.txt"}),
]


@pytest.mark.parametrize("text,args", QWEN_LITERAL_MENTIONS)
def test_qwen_compact_literal_parameter_mention_still_parses(text, args):
    tools = {**TOOLS, **GEO}
    _out, calls, _fams = t.extract_tool_calls(text, tools)
    assert [_args(c) for c in calls] == [args]


@pytest.mark.parametrize("text,args", QWEN_LITERAL_MENTIONS)
@pytest.mark.parametrize("size", [1, 7, 10_000])
def test_stream_qwen_compact_literal_parameter_mention_still_parses(text, args, size):
    pieces = [text[i:i + size] for i in range(0, len(text), size)]
    out, _rw = _run(pieces, tools={**TOOLS, **GEO})
    assert [json.loads(c["function"]["arguments"]) for c in _calls(out)] == [args]
    assert _content(out) == ""


# ── review fix round 5: the DSML guard looked for the wrong tag ─────────────

def test_dsml_truncated_parameter_is_rejected_quickly():
    """A DSML parameter with no closer must be refused, and without retrying.

    The guard counted the bare ``</parameter>`` a DSML body never contains, so
    it never fired and the non-greedy finditer retried from every opening tag.
    """
    import time

    n = 400
    body = "".join(f"<｜DSML｜parameter name=\"p{i}\">v{i}" for i in range(n))
    text = f"<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\">{body}</｜DSML｜invoke></｜DSML｜function_calls>"
    start = time.perf_counter()
    out, calls, _fams = t.extract_tool_calls(text, TOOLS)
    elapsed = time.perf_counter() - start
    assert calls == [] and out == text
    assert elapsed < 5.0, f"DSML scan took {elapsed:.2f}s"
