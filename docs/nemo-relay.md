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

## What it emits

- One agent scope for each invocation (a user submission can include several model calls and bash commands).
- Managed model execution around provider attempts, with the provider request body and assembled response.
- Managed bash execution events, including arguments, returned output, and a synthetic correlation identifier.
- Scope and call completion on success, model errors, and cancellation.

Events go to the caller's configured Relay subscribers and exporters. The integration does not install subscribers,
write an additional trace file, or flush subscribers at the end of each turn. Subscriber setup, output destinations,
and shutdown flushing belong to the embedding application. The tests explicitly attach their own subscribers.
Provider-owned authentication headers stay inside the transport callback and are not passed to Relay.

## Managed model execution

The prepared provider request and its actual send callback pass through `nemo_relay.llm.execute`. Registered Relay
request intercepts can rewrite the body and add headers. Execution intercepts can call `next_call(request)`, replace
its response, or return a cached response without contacting the provider. Conditional-execution guardrails can block
the call before transport execution. The integration installs no model policy of its own.

Interceptors receive each provider's prepared request body. Responses returned by `next_call` use **Freehand's
normalized response format**, not the provider's raw wire response: `output` is provider-native, `usage` uses the
Responses token shape, and `status` is `completed` or `incomplete`. A short-circuiting interceptor must return that
same format so Freehand can digest the reply and update its transcript and accounting.

The managed boundary supports Responses, Chat Completions, Anthropic Messages, and Copilot's SDK callback. HTTP
providers merge interceptor-added headers into their transport headers. Copilot has no inference-header interface
and explicitly rejects additional headers. Provider-specific request/response codecs are not configured in this POC.

## POC boundaries

The integration subclasses Agent in the application layer. The standalone runtime exposes a dependency-free
`Agent.execute_model` callback boundary whose default implementation calls the provider directly. The runtime files
copied into task containers still do not import Relay. This POC therefore does not instrument Harbor/container
benchmark runs. It does not change the system prompt, model tool definitions, model-managed context, or default
provider transport selection.

Bash and model calls use Relay's managed execution APIs, so registered middleware can participate. Streaming is
assembled by Freehand before the managed callback returns, rather than represented as Relay streaming events; use
the unary LLM execution-intercept API with this integration. Existing transport streaming still reaches Freehand's
UI as it arrives. Freehand owns retries, cancellation, and WebSocket-to-HTTP fallbacks. Chat Completions' fallback for
unsupported `stream_options` re-enters managed execution with the revised request, producing a separate span.
Freehand catches some tool failures and returns them as text, so a completed tool span does not by itself establish
that the shell command succeeded. Consult its output/exit status.

The subclass overrides internal Agent methods. These are a POC implementation, not a stable Freehand plugin API.
There is no Relay plugin-host configuration or exporter setup UI in this branch. Production follow-up should agree
on upstream extension boundaries, add provider-specific response annotations and pricing, and validate performance
before claiming benchmark equivalence or any cost savings.

## Local validation (December 4, 2026)

- Published `nemo-relay==1.0.0rc5` wheel on macOS ARM64 with Python 3.13.
- `uv run --extra relay pytest -q tests/test_nemo_relay.py`: 24 passed. Covers optional loading, Responses JSON/SSE,
  Chat Completions, Anthropic, model failure, cancellation, real SIGINT during bash, concurrent sessions, resumed
  invocations, actual tool-request middleware execution, and the headless application entry point. Also covers LLM
  request and execution intercepts that change actual wire requests and returned replies, cached responses that skip
  the network, blocking guardrails, Chat fallback, the Copilot SDK callback, and active model-stream cancellation.
  A dedicated check verifies that the integration does not register, deregister, or flush subscribers.
- Managed-execution regression checks (`test_nemo_relay.py`, `test_runtime.py`, `test_providers.py`,
  `test_provider_http.py`, `test_provider_conformance.py`, `test_transport.py`, `test_retry.py`, `test_compaction.py`,
  `test_copilot.py`): 347 passed, 1 skipped, including the 24 focused integration tests above.
- `uv run --extra relay pyflakes src tests`, `uv lock --check`, and `git diff --check`: passed.
- The full suite was not rerun for the managed-execution update. During initial POC validation it was stopped after
  three Anthropic model-discovery subprocess timeouts (813 passed, 3 skipped at interruption). An untouched archive
  of upstream commit `024c3fa` also reproduced an Anthropic model-discovery subprocess timeout with the same
  environment. The full suite is therefore not validated as passing.

All integration validation used scripted local model servers; no live model calls or performance benchmarks were run.
