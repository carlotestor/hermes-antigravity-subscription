"""Regression tests for agy thinking-trace recovery and reasoning_tokens accounting."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

from client import AntigravityClient
from stream import _TurnUsage, _delta_worker_usage

MODEL = "gemini-4-neon"


def _mock_proc(lines: list[str], *, alive: bool = True) -> MagicMock:
    proc = MagicMock()
    proc.stdin = MagicMock()
    proc.stderr = io.StringIO("")
    proc.poll.return_value = None if alive else 0
    proc.wait.return_value = 0
    proc.stdout.readline.side_effect = lines
    return proc


def _write_transcript(gemini_dir: Path, cid: str, rows: list[dict[str, Any]]) -> Path:
    path = gemini_dir / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _turn_lines(*turns: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for turn in turns:
        lines.extend(json.dumps(event) + "\n" for event in turn)
    lines.append("")
    return lines


def _collect_stream(stream) -> tuple[str, str, list[Any], Any]:
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: list[Any] = []
    usage = None
    for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        for choice in getattr(chunk, "choices", []):
            delta = getattr(choice, "delta", None)
            if not delta:
                continue
            if getattr(delta, "content", None):
                content.append(delta.content)
            r = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if r:
                reasoning.append(r)
            if getattr(delta, "tool_calls", None):
                tool_calls.extend(delta.tool_calls)
    return "".join(content), "".join(reasoning), tool_calls, usage


class ThinkingTraceAndUsageTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
            patch("client.is_authenticated", return_value=True),
            patch("process.resolve_real_token_path", return_value=None),
            patch("client.resolve_agy_command", return_value="agy"),
            patch("models.load_catalog", return_value={}),
            patch("process._link_macos_keychains"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _client(self) -> AntigravityClient:
        temp_dir = tempfile.TemporaryDirectory(prefix="hermes_agy_think_")
        self.addCleanup(temp_dir.cleanup)
        client = AntigravityClient(cwd=temp_dir.name)
        self.addCleanup(client.close)
        return client

    def test_turn_usage_exposes_reasoning_tokens_and_worker_deltas(self):
        from agent.usage_pricing import normalize_usage

        baseline: dict[str, int] = {}
        u1 = _delta_worker_usage(
            {"input_tokens": 1000, "output_tokens": 200, "cache_read_tokens": 0, "thinking_tokens": 140},
            baseline,
        ).as_chat_usage()
        u2 = _delta_worker_usage(
            {"input_tokens": 1500, "output_tokens": 350, "cache_read_tokens": 900, "thinking_tokens": 410},
            baseline,
        ).as_chat_usage()
        self.assertEqual(u1.completion_tokens_details.reasoning_tokens, 140)
        self.assertEqual(u2.completion_tokens_details.reasoning_tokens, 270)
        c1 = normalize_usage(u1, provider="antigravity-subscription-directsdk", api_mode="chat_completions")
        c2 = normalize_usage(u2, provider="antigravity-subscription-directsdk", api_mode="chat_completions")
        self.assertEqual(c1.reasoning_tokens, 140)
        self.assertEqual(c2.reasoning_tokens, 270)
        self.assertEqual(_TurnUsage(10, 5, 0).as_chat_usage().completion_tokens_details.reasoning_tokens, 0)

    def test_streaming_and_nonstreaming_recover_thinking_from_transcript_by_step_index(self):
        client = self._client()
        cid = "conv-think-multi"
        _write_transcript(
            client._isolated_gemini_dir,
            cid,
            [
                {"type": "USER_INPUT", "step_index": 0, "content": "turn 1"},
                {"type": "PLANNER_RESPONSE", "step_index": 1, "thinking": "First turn reasoning"},
            ],
        )
        turn1 = [
            {"event": "init", "conversation_id": cid},
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 1, "text_delta": "answer 1"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": "answer 1", "usage": {"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 80}}},
        ]
        turn2 = [
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 3, "text_delta": "answer 2"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": "answer 2", "usage": {"input_tokens": 220, "output_tokens": 45, "thinking_tokens": 195}}},
        ]
        proc = _mock_proc(_turn_lines(turn1, turn2))
        with (
            patch("subprocess.Popen", return_value=proc),
            patch.object(client, "_resolve_model_and_effort", return_value=(MODEL, "high")),
            patch("client._worker_cpu_seconds", return_value=None),
        ):
            stream1 = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "turn 1"}], stream=True
            )
            c1, r1, _, u1 = _collect_stream(stream1)
            # agy appends turn 2's PLANNER_RESPONSE during turn 2, after turn 1 finishes.
            _write_transcript(
                client._isolated_gemini_dir,
                cid,
                [
                    {"type": "USER_INPUT", "step_index": 2, "content": "turn 2"},
                    {"type": "PLANNER_RESPONSE", "step_index": 3, "thinking": "Second turn reasoning"},
                ],
            )
            res2 = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "user", "content": "turn 1"},
                    {"role": "assistant", "content": "answer 1"},
                    {"role": "user", "content": "turn 2"},
                ],
                stream=False,
            )
        self.assertEqual(c1, "answer 1")
        self.assertEqual(r1, "First turn reasoning")
        self.assertEqual(u1.completion_tokens_details.reasoning_tokens, 80)
        self.assertEqual(res2.choices[0].message.content, "answer 2")
        self.assertEqual(res2.choices[0].message.reasoning_content, "Second turn reasoning")
        self.assertEqual(res2.choices[0].message.reasoning, "Second turn reasoning")
        self.assertEqual(res2.usage.completion_tokens_details.reasoning_tokens, 115)

    def test_tool_call_turn_recovers_thinking_alongside_tool_calls(self):
        client = self._client()
        cid = "conv-think-tools"
        _write_transcript(
            client._isolated_gemini_dir,
            cid,
            [{"type": "PLANNER_RESPONSE", "step_index": 1, "thinking": "Need to inspect file first"}],
        )
        tc_text = '<tool_call>{"id":"call_1","type":"function","function":{"name":"read_file","arguments":{"path":"/tmp/a"}}}</tool_call>'
        turn = [
            {"event": "init", "conversation_id": cid},
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 1, "text_delta": tc_text}},
            {"event": "result", "result": {"status": "SUCCESS", "response": tc_text, "usage": {"input_tokens": 100, "output_tokens": 30, "thinking_tokens": 55}}},
        ]
        proc = _mock_proc(_turn_lines(turn))
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        with (
            patch("subprocess.Popen", return_value=proc),
            patch.object(client, "_resolve_model_and_effort", return_value=(MODEL, "high")),
            patch("client._worker_cpu_seconds", return_value=None),
        ):
            stream = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "read it"}], tools=tools, stream=True
            )
            _, r, tcs, usage = _collect_stream(stream)
        self.assertEqual(r, "Need to inspect file first")
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "read_file")
        self.assertEqual(usage.completion_tokens_details.reasoning_tokens, 55)

    def test_stdout_thinking_delta_streams_without_duplicating_transcript(self):
        client = self._client()
        cid = "conv-think-stdout"
        _write_transcript(
            client._isolated_gemini_dir,
            cid,
            [{"type": "PLANNER_RESPONSE", "step_index": 1, "thinking": "From transcript"}],
        )
        turn = [
            {"event": "init", "conversation_id": cid},
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 1, "thinking_delta": "Live ", "text_delta": ""}},
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 1, "thinking_delta": "thought", "text_delta": "ok"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": "ok", "usage": {"input_tokens": 50, "output_tokens": 5, "thinking_tokens": 12}}},
        ]
        proc = _mock_proc(_turn_lines(turn))
        with (
            patch("subprocess.Popen", return_value=proc),
            patch.object(client, "_resolve_model_and_effort", return_value=(MODEL, "high")),
            patch("client._worker_cpu_seconds", return_value=None),
        ):
            stream = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
            )
            c, r, _, _ = _collect_stream(stream)
        self.assertEqual(c, "ok")
        self.assertEqual(r, "Live thought")

    def test_partial_pre_offset_flush_recovers_all_turn_steps(self):
        client = self._client()
        cid = "conv-think-partial-flush"
        # Turn 1 (step 1) and Turn 2's first step (step 3) are on disk before stream
        # iteration records min_offset; step 4 arrives afterward.
        _write_transcript(
            client._isolated_gemini_dir,
            cid,
            [
                {"type": "PLANNER_RESPONSE", "step_index": 1, "thinking": "Old turn reasoning"},
                {"type": "PLANNER_RESPONSE", "step_index": 3, "thinking": "Turn 2 part A"},
            ],
        )
        turn1 = [
            {"event": "init", "conversation_id": cid},
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 1, "text_delta": "a1"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": "a1", "usage": {"input_tokens": 50, "output_tokens": 5, "thinking_tokens": 10}}},
        ]
        turn2 = [
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 3, "text_delta": "a2 "}},
            {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 4, "text_delta": "done"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": "a2 done", "usage": {"input_tokens": 90, "output_tokens": 15, "thinking_tokens": 35}}},
        ]
        proc = _mock_proc(_turn_lines(turn1, turn2))
        with (
            patch("subprocess.Popen", return_value=proc),
            patch.object(client, "_resolve_model_and_effort", return_value=(MODEL, "high")),
            patch("client._worker_cpu_seconds", return_value=None),
        ):
            _collect_stream(client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "t1"}], stream=True
            ))
            # Create stream2 (records min_offset after step 3), then agy flushes step 4.
            stream2 = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "user", "content": "t1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "t2"},
                ],
                stream=True,
            )
            it = iter(stream2)
            first_chunk = next(it)
            _write_transcript(
                client._isolated_gemini_dir,
                cid,
                [{"type": "PLANNER_RESPONSE", "step_index": 4, "thinking": "Turn 2 part B"}],
            )
            rest = list(it)
            chunks = [first_chunk, *rest]
        reasoning = "".join(
            (getattr(ch.choices[0].delta, "reasoning_content", None) or "")
            for ch in chunks
            if getattr(ch, "choices", None)
        )
        self.assertEqual(reasoning, "Turn 2 part A\n\nTurn 2 part B")

    def test_path_traversal_conversation_id_is_rejected(self):
        for cid in ("../escape", "C:escape"):
            with self.subTest(cid=cid):
                client = self._client()
                turn = [
                    {"event": "init", "conversation_id": cid},
                    {"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 1, "text_delta": "hi"}},
                    {"event": "result", "result": {"status": "SUCCESS", "response": "hi", "usage": {"input_tokens": 10, "output_tokens": 2}}},
                ]
                proc = _mock_proc(_turn_lines(turn))
                with (
                    patch("subprocess.Popen", return_value=proc),
                    patch.object(client, "_resolve_model_and_effort", return_value=(MODEL, "high")),
                    patch("client._worker_cpu_seconds", return_value=None),
                ):
                    stream = client.chat.completions.create(
                        model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
                    )
                    c, r, _, _ = _collect_stream(stream)
                self.assertEqual(c, "hi")
                self.assertEqual(r, "")


if __name__ == "__main__":
    unittest.main()
