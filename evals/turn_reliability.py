"""Offline recovery checks for Pipecat's Responses WebSocket service.

Run from a checkout with the OpenAI extra installed:
    PYTHONPATH=src python evals/turn_reliability.py

The transport, provider events, timer metrics and downstream text sink are
doubles. This checks request replay and emitted text, not audible playout.
Each JSON line is one trial. A failed invariant gives a nonzero exit code.
"""

import asyncio
import json
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from pipecat.services.llm_service import WebsocketReconnectedError
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService


@dataclass(frozen=True)
class Trial:
    fragments: int
    timeout_enabled: bool
    prior_turn: bool
    stale_lane: bool


def delta(text):
    return {"type": "response.output_text.delta", "delta": text}


def completed(identifier, text):
    item = {"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}]}
    return {"type": "response.completed", "response": {"id": identifier, "output": [item]}}


async def evaluate(case):
    # Keep actual request selection, event handling and previous-response cache.
    class Probe:
        _retry_on_timeout = case.timeout_enabled
        _retry_timeout_secs = 2
        _settings = SimpleNamespace(system_instruction=None)

        def __init__(self):
            self._clear_previous_response_state()
            self._draining_lanes = set()
            self._log_llm_response = Mock()
            self._build_response_params = dict
            self.get_llm_adapter = Mock(return_value=SimpleNamespace(
                get_llm_invocation_params=AsyncMock(side_effect=self.params)))
            self._ws_send = AsyncMock()
            self._ensure_connected = AsyncMock()
            self._push_llm_text = AsyncMock()
            self._report_event_usage = AsyncMock()
            self.start_ttfb_metrics = AsyncMock()
            self.stop_ttfb_metrics = AsyncMock()

        @staticmethod
        def params(context, **kwargs):
            return {"input": list(context)}

    for name in ("_clear_previous_response_state", "_process_context", "_receive_response_events",
                 "_store_previous_response_state", "_choose_next_response_lane",
                 "_apply_previous_response_optimization", "_hash_input_items",
                 "_starts_with_response_output"):
        setattr(Probe, name, vars(OpenAIResponsesLLMService)[name])

    service = Probe()
    history = [{"role": "user", "content": "hello"}]
    if case.prior_turn:
        service._ws_recv = AsyncMock(side_effect=[delta("Hi"), completed("first", "Hi")])
        await service._process_context(history)
        history.extend([{"role": "assistant", "content": "Hi"},
                        {"role": "user", "content": "continue"}])
        service._ws_send.reset_mock()
        service._push_llm_text.reset_mock()

    stream = [{"type": "response.created", "response": {"id": "second"}}]
    if case.stale_lane:
        stream.append({**delta("stale"), "stream_id": "abandoned"})
    words = [f"word-{i} " for i in range(case.fragments)]
    stream.extend(delta(word) for word in words)
    stream.extend([WebsocketReconnectedError(), delta("retry"), completed("third", "retry")])
    service._ws_recv = AsyncMock(side_effect=stream)
    interrupted = False
    try:
        await service._process_context(history)
    except RuntimeError as exc:
        if "partial response text" not in str(exc):
            raise
        interrupted = True

    requests = [call.args[0] for call in service._ws_send.await_args_list]
    emitted = [call.args[0] for call in service._push_llm_text.await_args_list]
    later = [*history, {"role": "assistant", "content": "".join(emitted)},
             {"role": "user", "content": "next"}]
    service._ws_recv = AsyncMock(side_effect=[delta("next answer"), completed("last", "next answer")])
    await service._process_context(later)
    following = service._ws_send.await_args.args[0]
    recovery = following if words else requests[-1]
    checks = {
        "initial_cache": ("previous_response_id" in requests[0]) == case.prior_turn,
        "retry_count": len(requests) == (1 if words else 2),
        "text": emitted == (words or ["retry"]),
        "interruption": interrupted == bool(words),
        "next_answer": service._push_llm_text.await_args.args == ("next answer",),
        "full_after_drop": recovery["input"] == (later if words else history),
        "cache_cleared": "previous_response_id" not in recovery,
    }
    return {**asdict(case), "failed": [key for key, ok in checks.items() if not ok]}


async def main():
    failures = 0
    for n in (0, 1, 2, 16):
        for mask in range(8):
            case = Trial(n, bool(mask & 1), bool(mask & 2), bool(mask & 4))
            result = await asyncio.wait_for(evaluate(case), timeout=5)
            failures += bool(result["failed"])
            print(json.dumps(result))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
