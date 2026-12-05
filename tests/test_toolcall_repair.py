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


def test_fenced_json_naming_declared_tool():
    text = 'Running:\n```json\n{"name": "bash", "arguments": {"command": "make"}}\n```\n'
    out, calls, fams = t.extract_tool_calls(text, TOOLS)
    assert fams == ["fence"] and out.strip() == "Running:"
    assert _args(calls[0]) == {"command": "make"}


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
    assert t.normalize_completion(data2, TOOLS) == ["arguments_repaired"]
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
