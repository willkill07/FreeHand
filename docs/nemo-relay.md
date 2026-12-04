# NeMo Relay proof of concept

This branch adds an optional native integration with **nemo-relay 1.0.0rc5** for application sessions. It requires
Python 3.11 or later. Freehand's normal installation and standalone benchmark runtime keep their existing requirements.

## Try it

From this checkout:

```bash
uv sync --extra dev --extra relay
FREEHAND_RELAY=1 uv run --extra relay freehand -p "inspect this project and summarize it"
```

Use your normal Freehand provider configuration and login. The example above makes real model calls. To exercise
the integration offline with scripted local model servers and real bash execution instead:

```bash
uv run --extra relay pytest -q tests/test_nemo_relay.py
```

For an installed checkout:

```bash
python3.11 -m pip install -e '.[relay]'
FREEHAND_RELAY=1 freehand
```

Set `FREEHAND_RELAY=1` on the process that starts `freehand web` to enable web and desktop-service sessions. An
already running service needs to be restarted with that environment. The packaged desktop application does not
include the optional wheel; use a service running from this checkout for the POC.

Without `FREEHAND_RELAY=1`, Freehand creates its original Agent and does not import NeMo Relay. Requesting Relay
without the optional package or on an unsupported Python version produces an explicit error.

## What it records

- One agent scope for each invocation (a user submission can include several model calls and bash commands).
- Paired model lifecycle events around provider attempts, with the provider request body and assembled response.
- Managed bash execution events, including arguments, returned output, and a synthetic correlation identifier.
- Scope and call completion on success, model errors, and cancellation.

Canonical ATOF JSON lines append to `relay.atof.jsonl` beside Freehand's existing call-trace files:

- Normal sessions: `$FREEHAND_HOME/trace/<session-id>/relay.atof.jsonl` (`FREEHAND_HOME` defaults to `~/.freehand`).
- A custom session root: the hidden sibling `.<session-name>.trace/relay.atof.jsonl`.

The trace stays outside the editable transcript. Each invocation's subscriber filters its own event hierarchy,
flushes before returning, and deregisters. Concurrent sessions do not share trace output. The file is created with
owner-only permissions. Model request/response content and command output are recorded, as with Freehand's existing
call trace; authentication headers and raw provider error bodies are not added to the Relay trace.

## POC boundaries

The integration subclasses Agent in the application layer. The runtime files copied into task containers are
unchanged and do not import Relay. This POC therefore does not instrument Harbor/container benchmark runs. It does
not change the system prompt, model tool definitions, model-managed context, or provider transport selection.

Bash uses Relay's managed tool API, so registered tool middleware can participate. No new middleware is installed by
the POC. Model calls use explicit start/end lifecycle APIs at Freehand's provider trace boundary; **model request and
execution intercepts are not supported yet**. Streaming is assembled by Freehand before the model end event, rather
than represented as Relay streaming events. Providers can implement transport fallbacks inside one recorded attempt.
Freehand catches some tool failures and returns them as text, so a completed tool span does not by itself establish
that the shell command succeeded. Consult its output/exit status.

The subclass overrides internal Agent methods. These are a POC implementation, not a stable Freehand plugin API.
There is no Relay plugin-host configuration or exporter setup UI in this branch. Production follow-up should agree
on upstream extension boundaries, add provider-specific response annotations and pricing, and validate performance
before claiming benchmark equivalence or any cost savings.

## Local validation (December 4, 2026)

- Published `nemo-relay==1.0.0rc5` wheel on macOS ARM64 with Python 3.13.
- `uv run --extra relay pytest -q tests/test_nemo_relay.py`: 14 passed. Covers optional loading, Responses JSON/SSE,
  Chat Completions, Anthropic, model failure, cancellation, real SIGINT during bash, concurrent sessions, resumed
  invocations, actual tool-request middleware execution, and the headless application entry point.
- Focused existing tests (`test_packaging.py`, `test_runtime.py`, `test_wrap.py`, `test_interactive.py`,
  `test_provider_http.py`): 89 passed, 1 skipped.
- `uv run --extra relay pyflakes src tests`, `uv lock --check`, and `git diff --check`: passed.
- The full suite was stopped after three Anthropic model-discovery subprocess timeouts (813 passed, 3 skipped at
  interruption). An untouched archive of upstream commit `024c3fa` also reproduced an Anthropic model-discovery
  subprocess timeout with the same environment. The full suite is therefore not validated as passing. A subsequent
  core run excluding model discovery was stopped after 136 passing tests; it was not a complete core-suite run.

All integration validation used scripted local model servers; no live model calls or performance benchmarks were run.
