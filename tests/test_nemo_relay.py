"""Offline integration tests against the published Relay wheel and real bash execution."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fake_providers import FakeAnthropic, FakeChat, _Server, text
from fakes import FakeResponses, call, make_session, say, send_json, transcript
from freehand.integrations import create_agent
from freehand.runtime.agent import Agent, Cancelled

relay = pytest.importorskip("nemo_relay")


def events(agent):
    return [json.loads(line) for line in (agent.trace.dir / "relay.atof.jsonl").read_text().splitlines()]


def spans(records, category):
    return [event for event in records if event.get("category") == category]


def test_disabled_keeps_plain_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEHAND_RELAY", raising=False)
    agent = create_agent(tmp_path / "plain")
    assert type(agent) is Agent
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
def test_native_model_and_tool_lifecycle(tmp_path, monkeypatch, stream):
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


def test_model_failure_closes_scope_and_model_span(tmp_path, monkeypatch):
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
    assert not agent._relay_model


def test_cancellation_closes_tool_and_agent_scopes(tmp_path, monkeypatch):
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


def test_concurrent_sessions_keep_separate_traces(tmp_path, monkeypatch):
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


def test_resumed_invocations_have_distinct_roots(tmp_path, monkeypatch):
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
def test_other_provider_paths_keep_model_and_tool_parentage(tmp_path, monkeypatch, provider):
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


def test_headless_application_path_uses_relay(tmp_path, monkeypatch):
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
import sys
from pathlib import Path
from freehand.integrations import create_agent
try:
    create_agent(Path(sys.argv[1])).run()
except KeyboardInterrupt:
    sys.exit(130)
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
    records = events(Agent(root))
    assert [e["scope_category"] for e in spans(records, "tool")] == ["start", "end"]
    assert spans(records, "agent")[-1]["metadata"]["error.type"] == "KeyboardInterrupt"
