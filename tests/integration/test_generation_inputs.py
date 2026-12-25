from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SESSION = "cccccccc-3333-3333-3333-333333333333"


def user_row(session_id: str, index: int, text: str) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": f"2026-08-11T14:{index:02d}:00.000Z",
        "sessionId": session_id,
        "uuid": f"user-row-{index}",
        "message": {"role": "user", "content": text},
    }


def assistant_row(
    session_id: str, index: int, content: Any, *, part: int = 0
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": f"2026-08-11T14:{index:02d}:{10 + part}.000Z",
        "sessionId": session_id,
        "uuid": f"assistant-row-{index}-{part}",
        "message": {
            "id": f"msg-{index}-{part}",
            "role": "assistant",
            "model": "claude-test",
            "content": content,
            "usage": {"input_tokens": 2, "output_tokens": 540},
        },
    }


def tool_result_row(session_id: str, index: int, tool_use_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": f"2026-08-11T14:{index:02d}:20.000Z",
        "sessionId": session_id,
        "uuid": f"tool-result-{tool_use_id}",
        "message": {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
            ],
        },
    }


def simple_turn_rows(session_id: str, index: int) -> list[dict[str, Any]]:
    return [
        user_row(session_id, index, f"Question {index}?"),
        assistant_row(session_id, index, [{"type": "text", "text": f"Answer {index}."}]),
    ]


def tool_turn_rows(session_id: str, index: int) -> list[dict[str, Any]]:
    """A turn with two generations: tool call first, then the answer."""
    tool_use_id = f"toolu-{index}"
    return [
        user_row(session_id, index, f"Question {index}?"),
        assistant_row(
            session_id, index,
            [{"type": "tool_use", "id": tool_use_id, "name": "Read",
              "input": {"file_path": "README.md"}}],
            part=0,
        ),
        tool_result_row(session_id, index, tool_use_id, "file content"),
        assistant_row(
            session_id, index,
            [{"type": "text", "text": f"Answer {index}."}],
            part=1,
        ),
    ]


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def config_for(hook_module: Any) -> Any:
    return hook_module.LangfuseConfig("public", "secret", "https://example.test", "user-1")


def generations(fake_langfuse: Any) -> list[Any]:
    return [o for o in fake_langfuse.observations if o.as_type == "generation"]


def generation_inputs(fake_langfuse: Any) -> list[Any]:
    return [g.kwargs.get("input") for g in generations(fake_langfuse)]


def test_generation_input_carries_only_the_new_messages(
    hook_module, fake_langfuse, isolated_hook_state, tmp_path
):
    # Repeating the conversation on every generation made the payload and the
    # hook's memory grow with the square of the session length.
    transcript = tmp_path / f"{SESSION}.jsonl"
    write_rows(transcript, tool_turn_rows(SESSION, 1) + simple_turn_rows(SESSION, 2))
    config = config_for(hook_module)
    hook_module.emit_new_turns_from_transcript(fake_langfuse, config, SESSION, transcript)
    append_rows(transcript, simple_turn_rows(SESSION, 3))
    hook_module.emit_new_turns_from_transcript(fake_langfuse, config, SESSION, transcript)

    inputs = generation_inputs(fake_langfuse)
    assert len(inputs) == 4
    assert inputs[0] == {"role": "user", "content": "Question 1?"}
    assert inputs[1]["role"] == "tool"
    assert [result["tool_use_id"] for result in inputs[1]["tool_results"]] == ["toolu-1"]
    assert inputs[2] == {"role": "user", "content": "Question 2?"}
    assert inputs[3] == {"role": "user", "content": "Question 3?"}
    for generation in generations(fake_langfuse):
        assert "history" not in generation.kwargs["metadata"]


def test_main_transcript_is_not_read_from_the_start_again(
    hook_module, fake_langfuse, isolated_hook_state, tmp_path, monkeypatch
):
    transcript = tmp_path / f"{SESSION}.jsonl"
    write_rows(transcript, simple_turn_rows(SESSION, 1))
    full_reads: list[Path] = []
    monkeypatch.setattr(hook_module, "read_subagent_jsonl", full_reads.append)

    hook_module.emit_new_turns_from_transcript(
        fake_langfuse, config_for(hook_module), SESSION, transcript
    )

    assert generation_inputs(fake_langfuse) == [{"role": "user", "content": "Question 1?"}]
    assert full_reads == []


def test_subagent_generation_input_carries_only_the_new_messages(
    hook_module, fake_langfuse, tmp_path
):
    subagent_path = tmp_path / "agent.jsonl"
    write_rows(
        subagent_path,
        simple_turn_rows("agent-session", 1) + simple_turn_rows("agent-session", 2),
    )

    hook_module.emit_subagent_observations(
        fake_langfuse,
        None,
        {"path": subagent_path, "agent_type": "test", "description": "demo"},
        None,
    )

    assert generation_inputs(fake_langfuse) == [
        {"role": "user", "content": "Question 1?"},
        {"role": "user", "content": "Question 2?"},
    ]


def test_subagent_reader_keeps_rows_with_unicode_line_separators(hook_module, tmp_path):
    path = tmp_path / "agent.jsonl"
    path.write_text(
        json.dumps({"text": "a\u2028b"}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    assert hook_module.read_subagent_jsonl(path) == [{"text": "a\u2028b"}]
