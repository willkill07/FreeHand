"""Opt-in NeMo Relay 1.0.0rc5 POC, outside Freehand's standalone runtime.

Tool and model calls use managed execution around the real provider callbacks. Provider transports, streaming,
retries and authentication remain owned by Freehand.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable

import nemo_relay as relay

from freehand.runtime.agent import Agent


class RelayAgent(Agent):
    def run_turn(self, interactive: bool = False) -> tuple[str, str]:
        handle = relay.scope.push("freehand", relay.ScopeType.Agent, metadata={"freehand.session": str(self.h)})
        metadata: dict[str, Any] = {"otel.status_code": "ERROR"}
        result = None
        try:
            result = super().run_turn(interactive)
            metadata = {"otel.status_code": "OK" if result[0] in ("done", "replied") else "ERROR",
                        "freehand.status": result[0]}
            return result
        except BaseException as exc:
            metadata["error.type"] = type(exc).__name__
            raise
        finally:
            relay.scope.pop(handle, output={"status": result[0]} if result else None, metadata=metadata)

    def execute_model(self, body: dict[str, Any],
                      send: Callable[[dict[str, Any], dict[str, str]], dict[str, Any]]) -> dict[str, Any]:
        parent = relay.scope.get_handle()

        async def run() -> dict[str, Any]:
            def invoke(request: relay.LLMRequest) -> dict[str, Any]:
                if not isinstance(request.content, dict):
                    raise TypeError("A Freehand provider request must be a JSON object")
                return send(request.content, request.headers)

            return await relay.llm.execute(
                str(self.cfg.get("provider") or "openai-responses"), relay.LLMRequest({}, body), invoke,
                handle=parent, model_name=str(body.get("model") or self.cfg["model"]),
                metadata={"freehand.turn": self.meta["turn"]},
            )

        with asyncio.Runner() as runner:
            return runner.get_loop().run_until_complete(run())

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
