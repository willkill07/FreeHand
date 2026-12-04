"""Opt-in NeMo Relay 1.0.0rc5 POC, outside Freehand's standalone runtime.

Tools use managed execution. Model calls use explicit lifecycle events at the existing provider trace boundary,
so provider transports, streaming, retries and authentication remain owned by Freehand.
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

import nemo_relay as relay

from freehand.runtime.agent import Agent


class RelayAgent(Agent):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self._relay_model = None

    def run_turn(self, interactive: bool = False) -> tuple[str, str]:
        invocation = uuid.uuid4().hex
        subscriber = f"freehand-{invocation}"
        owned: set[str] = set()
        path = self.trace.dir / "relay.atof.jsonl"
        # Keep removed context outside the editable transcript, as Freehand's own call trace does.
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8") as output:
            def record(event: Any) -> None:
                data = event.to_dict()
                if ((data.get("metadata") or {}).get("freehand.invocation") == invocation
                        or data.get("parent_uuid") in owned or data["uuid"] in owned):
                    owned.add(data["uuid"])
                    output.write(json.dumps(data, ensure_ascii=False) + "\n")

            relay.subscribers.register(subscriber, record)
            handle = None
            metadata: dict[str, Any] = {"otel.status_code": "ERROR"}
            result = None
            try:
                handle = relay.scope.push("freehand", relay.ScopeType.Agent, metadata={
                    "freehand.session": self.h.name, "freehand.invocation": invocation,
                })
                result = super().run_turn(interactive)
                metadata = {"otel.status_code": "OK" if result[0] in ("done", "replied") else "ERROR",
                            "freehand.status": result[0]}
                return result
            except BaseException as exc:
                metadata["error.type"] = type(exc).__name__
                raise
            finally:
                try:
                    if handle is not None:
                        relay.scope.pop(handle, output={"status": result[0]} if result else None, metadata=metadata)
                    relay.subscribers.flush()
                finally:
                    relay.subscribers.deregister(subscriber)

    def sending(self, body: dict[str, Any], key: str, cache_points: list[int] | None = None) -> None:
        super().sending(body, key, cache_points)
        # A provider can retry with a changed request inside one send (e.g. unsupported stream_options).
        self._end_model(None, {"otel.status_code": "ERROR", "freehand.status": "request_replaced"})
        self._relay_model = relay.llm.call(
            str(self.cfg.get("provider") or "openai"), relay.LLMRequest({}, body),
            model_name=str(self.cfg["model"]), metadata={"freehand.turn": self.meta["turn"]},
        )

    def _end_model(self, response: Any, metadata: dict[str, Any]) -> None:
        handle, self._relay_model = self._relay_model, None
        if handle is not None:
            relay.llm.call_end(handle, response, metadata=metadata)

    def _send_once(self, token: str | None, kind: str) -> dict[str, Any]:
        try:
            response = super()._send_once(token, kind)
        except BaseException as exc:
            # Authentication headers and raw provider error bodies do not belong in this extra trace.
            self._end_model(None, {"otel.status_code": "ERROR", "error.type": type(exc).__name__})
            raise
        self._end_model(response, {"otel.status_code": "OK"})
        return response

    def tool_bash(self, args: dict[str, Any], k: int) -> str:
        parent = relay.scope.get_handle()
        execute = super().tool_bash

        async def run() -> str:
            def invoke(request: Any) -> Any:
                return relay.ToolExecutionResult(execute(request, k))

            result = await relay.tools.execute(
                "bash", args, invoke, handle=parent,
                tool_call_id=f"{self.meta['session_id']}:{self.meta['turn']}:{k}",
            )
            return result.result

        # Runner.run installs its own SIGINT handler; keep Freehand's synchronous bash interrupt behavior.
        with asyncio.Runner() as runner:
            return runner.get_loop().run_until_complete(run())
