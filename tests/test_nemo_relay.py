"""Offline integration tests against the published Relay wheel and real bash execution."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fake_providers import FakeAnthropic, FakeChat, _Server, text
from fakes import FakeResponses, call, make_session, say, send_json, transcript
from freehand.integrations import create_agent
from freehand.runtime.agent import Agent, Cancelled

relay = pytest.importorskip("nemo_relay")


@pytest.fixture
def events():
    records = []
    relay.subscribers.register("freehand-test-capture", lambda event: records.append(event.to_dict()))

    def captured(agent):
        relay.subscribers.flush()
        owned, selected = set(), []
        for event in records:
            if ((event.get("metadata") or {}).get("freehand.session") == str(agent.h)
                    or event.get("parent_uuid") in owned or event["uuid"] in owned):
                owned.add(event["uuid"])
                selected.append(event)
        return selected

    try:
        yield captured
    finally:
        relay.subscribers.flush()
        relay.subscribers.deregister("freehand-test-capture")


def spans(records, category):
    return [event for event in records if event.get("category") == category]


def test_disabled_keeps_plain_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEHAND_RELAY", raising=False)
    agent = create_agent(tmp_path / "plain")
    assert type(agent) is Agent
    assert not (agent.trace.dir / "relay.atof.jsonl").exists()


def test_run_turn_does_not_install_or_flush_subscribers(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_RELAY", "1")

    def unexpected(*args, **kwargs):
        pytest.fail("Subscriber setup and flushing belong to the caller")

    for name in ("register", "deregister", "flush"):
        monkeypatch.setattr(relay.subscribers, name, unexpected)
    server = FakeResponses([[say("done")]])
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        assert agent.run() == 0
    finally:
        server.close()
    assert not (agent.trace.dir / "relay.atof.jsonl").exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_optional_dependency_is_loaded_only_when_enabled(tmp_path, enabled):
    code = '''
import importlib.abc
import sys
from pathlib import Path
class MissingRelay(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "nemo_relay":
            raise ModuleNotFoundError("no optional wheel", name=fullname)
sys.meta_path.insert(0, MissingRelay())
from freehand.integrations import create_agent
try:
    agent = create_agent(Path(sys.argv[1]))
except RuntimeError as exc:
    assert "freehand-ai[relay]" in str(exc)
    print("missing optional dependency")
else:
    assert "nemo_relay" not in sys.modules
    print("plain runtime")
'''
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "session")],
                            env={**os.environ, "FREEHAND_RELAY": "1" if enabled else "0"},
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ("missing optional dependency" if enabled else "plain runtime")


@pytest.mark.parametrize("stream", [False, True])
def test_native_model_and_tool_lifecycle(tmp_path, monkeypatch, stream, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([[call("bash", 1, command="printf hello")], [say("done")]])
    try:
        root = make_session(tmp_path, server.url + "/v1", stream=stream)
        agent = create_agent(root)
        assert agent.run() == 0
    finally:
        server.close()
    records = events(agent)
    roots = spans(records, "agent")
    assert [event["scope_category"] for event in roots] == ["start", "end"]
    assert len(spans(records, "llm")) == 4
    tools = spans(records, "tool")
    assert [event["scope_category"] for event in tools] == ["start", "end"]
    assert tools[0]["uuid"] == tools[1]["uuid"]
    assert all(event["parent_uuid"] == roots[0]["uuid"] for event in spans(records, "llm") + tools)
    assert "hello" in next(item["output"] for item in transcript(root) if item.get("type") == "function_call_output")
    assert server.requests[0]["tools"][0]["name"] == "bash"
    assert len(server.requests[0]["tools"]) == 1
    assert roots[-1]["metadata"]["freehand.status"] == "done"


def test_model_failure_closes_scope_and_model_span(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    def reject(handler, index, body):
        send_json(handler, 400, {"error": {"message": "bad request"}})

    server = _Server(reject)
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        assert agent.run() == 1
    finally:
        server.close()
    records = events(agent)
    assert [e["scope_category"] for e in spans(records, "llm")] == ["start", "end"]
    assert spans(records, "llm")[-1]["metadata"]["otel.status_code"] == "ERROR"
    assert spans(records, "agent")[-1]["metadata"]["otel.status_code"] == "ERROR"


def test_cancellation_closes_tool_and_agent_scopes(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([[call("bash", 1, command="printf never")]])
    try:
        agent = create_agent(make_session(tmp_path, server.url))

        def cancel(command):
            agent.cancel()

        agent.pre_bash_hook = cancel
        with pytest.raises(Cancelled):
            agent.run()
    finally:
        server.close()
    records = events(agent)
    assert [e["scope_category"] for e in spans(records, "tool")] == ["start", "end"]
    assert spans(records, "agent")[-1]["metadata"]["error.type"] == "Cancelled"


def test_concurrent_sessions_keep_separate_traces(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    servers = [FakeResponses([[call("bash", 1, command=f"printf session{i}")], [say("done")]]) for i in range(2)]
    try:
        agents = [create_agent(make_session(tmp_path / str(i), server.url)) for i, server in enumerate(servers)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(lambda agent: agent.run(), agents)) == [0, 0]
    finally:
        for server in servers:
            server.close()
    for i, agent in enumerate(agents):
        records = events(agent)
        assert len(spans(records, "agent")) == 2
        tools = json.dumps(spans(records, "tool"))
        assert f"session{i}" in tools
        assert f"session{1-i}" not in tools


def test_resumed_invocations_have_distinct_roots(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([[say("first")], [say("second")]])
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        assert agent.run() == 0
        assert agent.submit("continue") == ("replied", "second")
    finally:
        server.close()
    roots = spans(events(agent), "agent")
    assert [e["scope_category"] for e in roots] == ["start", "end", "start", "end"]
    assert roots[0]["uuid"] != roots[2]["uuid"]


@pytest.mark.parametrize("provider", ["openai-chat", "anthropic"])
def test_other_provider_paths_keep_model_and_tool_parentage(tmp_path, monkeypatch, provider, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    monkeypatch.setenv("FREEHAND_TEST_KEY", "fake-local-test-key")
    if provider == "anthropic":
        from fake_providers import tool_use
        server = FakeAnthropic([[tool_use("bash", 1, command="printf hello")], [text("done")]])
    else:
        server = FakeChat([{"tool_calls": [("bash", {"command": "printf hello"})]}, {"content": "done"}])
    try:
        agent = create_agent(make_session(tmp_path, server.url + "/v1", provider=provider,
                                          api_key_env="FREEHAND_TEST_KEY"))
        assert agent.run() == 0
    finally:
        server.close()
    records = events(agent)
    assert len(spans(records, "llm")) == 4
    assert len(spans(records, "tool")) == 2
    root = spans(records, "agent")[0]["uuid"]
    assert all(e["parent_uuid"] == root for e in spans(records, "llm") + spans(records, "tool"))
    assert "fake-local-test-key" not in json.dumps(records)


def test_managed_tool_request_middleware_changes_actual_execution(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([[call("bash", 1, command="printf original")], [say("done")]])
    seen = []

    def rewrite(name, args):
        seen.append(args["command"])
        return {**args, "command": "printf intercepted"}

    relay.intercepts.register_tool_request("freehand-test-rewrite", 10, False, rewrite)
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        assert agent.run() == 0
    finally:
        relay.intercepts.deregister_tool_request("freehand-test-rewrite")
        server.close()
    assert seen == ["printf original"]
    result = next(item["output"] for item in transcript(agent.h) if item.get("type") == "function_call_output")
    assert "intercepted" in result and "original" not in result


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_llm_execution_intercept_controls_wire_request_and_returned_reply(tmp_path, monkeypatch, provider, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    monkeypatch.setenv("FREEHAND_TEST_KEY", "fake-local-test-key")
    if provider == "anthropic":
        server = FakeAnthropic([[text("original")]])
        output = [text("intercepted")]
    elif provider == "openai-chat":
        server = FakeChat([{"content": "original"}])
        output = {"role": "assistant", "content": "intercepted"}
    else:
        server = FakeResponses([[say("original")]])
        output = [say("intercepted")]
    seen = []

    async def intercept(name, request, context, next_call):
        seen.append(name)
        rewritten = relay.LLMRequest({"X-Relay-POC": "managed"}, {**request.content, "model": "relay-model"})
        response = await next_call(rewritten)
        return {**response, "output": output}

    relay.intercepts.register_llm_execution("freehand-llm-test", 10, intercept)
    try:
        agent = create_agent(make_session(tmp_path, server.url + "/v1", provider=provider,
                                          api_key_env="FREEHAND_TEST_KEY"))
        assert agent.run() == 0
    finally:
        relay.intercepts.deregister_llm_execution("freehand-llm-test")
        server.close()
    assert seen == [provider]
    assert len(server.requests) == 1 and server.requests[0]["model"] == "relay-model"
    assert {k.lower(): v for k, v in server.headers[0].items()}["x-relay-poc"] == "managed"
    assert agent.meta["finish_summary"] == "intercepted"
    assert agent.cfg["model"] == "fake"
    assert len(spans(events(agent), "llm")) == 2
    assert "fake-local-test-key" not in json.dumps(events(agent))


def test_llm_execution_intercept_can_skip_the_provider(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([])

    async def cached(name, request, context, next_call):
        return {"output": [say("cached reply")], "status": "completed", "model": "fake",
                "usage": {"input_tokens": 0, "output_tokens": 0}}

    relay.intercepts.register_llm_execution("freehand-llm-cache", 10, cached)
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        assert agent.run() == 0
    finally:
        relay.intercepts.deregister_llm_execution("freehand-llm-cache")
        server.close()
    assert server.requests == []
    assert agent.meta["finish_summary"] == "cached reply"
    assert [e["scope_category"] for e in spans(events(agent), "llm")] == ["start", "end"]


def test_llm_request_intercept_reaches_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([[say("done")]])

    def rewrite(name, request, annotated):
        return relay.LLMRequestInterceptOutcome(
            relay.LLMRequest({"X-Request-Intercept": "yes"}, {**request.content, "model": "request-model"}),
            annotated,
        )

    relay.intercepts.register_llm_request("freehand-llm-request", 10, False, rewrite)
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        assert agent.run() == 0
    finally:
        relay.intercepts.deregister_llm_request("freehand-llm-request")
        server.close()
    assert server.requests[0]["model"] == "request-model"
    assert {k.lower(): v for k, v in server.headers[0].items()}["x-request-intercept"] == "yes"


def test_llm_guardrail_blocks_network_execution(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([])
    relay.guardrails.register_llm_conditional_execution("freehand-llm-block", 10, lambda request: "blocked by test")
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        with pytest.raises(RuntimeError, match="blocked by test"):
            agent.run()
    finally:
        relay.guardrails.deregister_llm_conditional_execution("freehand-llm-block")
        server.close()
    assert server.requests == []
    assert spans(events(agent), "agent")[-1]["metadata"]["otel.status_code"] == "ERROR"


def test_chat_fallback_runs_managed_execution_for_both_attempts(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeChat([("error", 400, {"error": {"message": "unsupported stream_options"}}),
                       {"content": "done"}])
    attempts = []

    async def track(name, request, context, next_call):
        attempts.append("stream_options" in request.content)
        return await next_call(request)

    relay.intercepts.register_llm_execution("freehand-llm-fallback", 10, track)
    try:
        agent = create_agent(make_session(tmp_path, server.url + "/v1", provider="openai-chat"))
        assert agent.run() == 0
    finally:
        relay.intercepts.deregister_llm_execution("freehand-llm-fallback")
        server.close()
    assert attempts == [True, False]
    models = spans(events(agent), "llm")
    assert [e["scope_category"] for e in models] == ["start", "end", "start", "end"]
    assert models[1]["metadata"]["otel.status_code"] == "ERROR"
    assert models[3]["metadata"]["otel.status_code"] == "OK"


def test_copilot_execution_intercept_wraps_sdk_callback(tmp_path, monkeypatch, events):
    from freehand.runtime import copilot

    monkeypatch.setenv("FREEHAND_RELAY", "1")
    sent = []

    class Bridge:
        def request(self, operation, body, **kwargs):
            sent.append((operation, body))
            return {"output": {"role": "assistant", "content": "done"}, "status": "completed",
                    "model": body["model"], "usage": {"input_tokens": 1, "output_tokens": 1}}

    monkeypatch.setattr(copilot, "Bridge", Bridge)

    async def intercept(name, request, context, next_call):
        return await next_call(relay.LLMRequest({}, {**request.content, "model": "rewritten-copilot"}))

    relay.intercepts.register_llm_execution("freehand-copilot-execution", 10, intercept)
    try:
        agent = create_agent(make_session(tmp_path, "https://api.githubcopilot.com", provider="copilot", auth="auto"))
        agent.credentials = lambda force=False: (None, "copilot")
        assert agent.run() == 0
    finally:
        relay.intercepts.deregister_llm_execution("freehand-copilot-execution")
    assert len(sent) == 1 and sent[0][0] == "call" and sent[0][1]["model"] == "rewritten-copilot"
    assert len(spans(events(agent), "llm")) == 2


def test_cancelling_active_model_stream_closes_managed_span(tmp_path, monkeypatch, events):
    monkeypatch.setenv("FREEHAND_RELAY", "1")
    started, release = threading.Event(), threading.Event()

    def wait_for_cancel(handler, index, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(b'data: {"type":"response.created","response":{"id":"waiting"}}\n\n')
        handler.wfile.flush()
        started.set()
        release.wait(10)

    server = _Server(wait_for_cancel)
    try:
        agent = create_agent(make_session(tmp_path, server.url))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(agent.run)
            try:
                assert started.wait(5)
                agent.cancel()
                with pytest.raises(Cancelled):
                    future.result(timeout=5)
            finally:
                release.set()
    finally:
        server.close()
    models = spans(events(agent), "llm")
    assert [e["scope_category"] for e in models] == ["start", "end"]
    assert models[-1]["metadata"]["otel.status_code"] == "ERROR"


def test_headless_application_path_uses_relay(tmp_path, monkeypatch, events):
    import io
    from rich.console import Console
    from freehand import ui

    monkeypatch.setenv("FREEHAND_RELAY", "1")
    server = FakeResponses([[say("done")]])
    try:
        root = make_session(tmp_path, server.url)
        assert ui.run_headless(root, console=Console(file=io.StringIO())) == (0, "done")
    finally:
        server.close()
    records = events(Agent(root))
    assert len(spans(records, "agent")) == len(spans(records, "llm")) == 2


def test_keyboard_interrupt_stops_running_bash_and_closes_trace(tmp_path):
    marker = tmp_path / "started"
    server = FakeResponses([[call("bash", 1, command=f"touch '{marker}'; sleep 30")]])
    process = None
    try:
        root = make_session(tmp_path, server.url)
        code = '''
import json
import sys
from pathlib import Path
import nemo_relay as relay
from freehand.integrations import create_agent
records = []
relay.subscribers.register("signal-test-capture", lambda event: records.append(event.to_dict()))
code = 0
try:
    create_agent(Path(sys.argv[1])).run()
except KeyboardInterrupt:
    code = 130
finally:
    relay.subscribers.flush()
    relay.subscribers.deregister("signal-test-capture")
    print(json.dumps(records))
sys.exit(code)
'''
        process = subprocess.Popen([sys.executable, "-c", code, str(root)],
                                   env={**os.environ, "FREEHAND_RELAY": "1"},
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 10
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists(), "bash did not start"
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 130, stderr
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate()
        server.close()
    records = json.loads(stdout)
    assert [e["scope_category"] for e in spans(records, "tool")] == ["start", "end"]
    assert spans(records, "agent")[-1]["metadata"]["error.type"] == "KeyboardInterrupt"
