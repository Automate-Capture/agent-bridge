# AgentBridge

AgentBridge is a Python library that converts messages between the formats used by different AI agent frameworks (LangChain tool calls, AutoGPT tasks, event streams) by way of one shared message format.

> **Status:** an experimental implementation from the Research Radar pipeline, installed from source. The repository has unit tests and no recorded benchmarks. There is no `gateway` module (`openclaw_gateway.Gateway` is always `None`), and the command-line commands only print messages. Published code alone does not establish independent reproduction or production readiness.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-informational.svg)](https://automate-capture.github.io/agent-bridge/)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/translate-dark.svg">
    <img src="docs/assets/figures/translate-light.svg" alt="A LangChain tool call named analyze_document is read by LangChainAdapter.ingest into a CanonicalMessage with intent analyze and a payload of document_id, format and size, then written by AutoGPTAdapter.egress as an AutoGPT task with the same document id, format and size. A ConversationRouter, shown separately, looks up the primary agent and fallbacks for a conversation id." width="820">
  </picture>
</p>

Agent frameworks each describe a request differently: a LangChain tool call is a `tool_calls` list, an AutoGPT task is a nested `task` object. Connecting two of them normally means writing a converter for that pair. AgentBridge instead gives each framework an *adapter* that reads its format into a `CanonicalMessage` and writes a `CanonicalMessage` back out, so adding a framework means writing one adapter. Around that sit a router that looks up which agent handles a conversation (and which agents to try if it fails), and helpers for protocol choice, duplicate detection, state and a write-ahead log.

"Semantic" here has a narrow meaning: the adapter reads the function name or task shape into one of three intents (`analyze`, `delegate`, `stream_result`), and `CanonicalMessage` checks that the payload has the fields that intent needs. The router does not look at the intent.

## Install

```bash
git clone https://github.com/Automate-Capture/agent-bridge.git
cd agent-bridge
pip install -e ".[dev]"
```

Python 3.10 or later. The repository is `agent-bridge`; the Python package is **`openclaw_gateway`** and the command is `openclaw-gateway`.

## Try it

Read a LangChain tool call into the canonical format and write it out as an AutoGPT task:

```python
import asyncio
import json

from openclaw_gateway.adapters.autogpt import AutoGPTAdapter
from openclaw_gateway.adapters.langchain import LangChainAdapter


async def main():
    langchain = LangChainAdapter(agent_id="my_langchain_agent")
    autogpt = AutoGPTAdapter(agent_id="my_autogpt_agent")

    raw = json.dumps({
        "tool_calls": [{
            "id": "call_abc123",
            "function": "analyze_document",
            "arguments": {"document_id": "doc_001", "format": "pdf", "size": 1048576},
        }]
    }).encode("utf-8")

    canonical = await langchain.ingest(raw)
    print(canonical.intent)    # analyze
    print(canonical.payload)   # {'document_id': 'doc_001', 'format': 'pdf', 'size': 1048576}
    print((await autogpt.egress(canonical)).decode())


asyncio.run(main())
```

The last line prints an AutoGPT task such as
`{"task": {"id": "<uuid>", "description": "doc_001", "format": "pdf", "size": 1048576, "subtasks": []}}`.
The `id` is a fresh UUID each run. This example was run once against the code in this repository.

## How it works

**Adapters** subclass `ProtocolAdapter` and implement two async methods: `ingest(raw_message: bytes)` returns a `CanonicalMessage`, and `egress(canonical)` returns bytes. The built-in ones are `LangChainAdapter`, `AutoGPTAdapter` and `EventStreamAdapter`. When a message came from the same framework, the adapter keeps the original (`tool_calls` or the AutoGPT task) in `metadata` and writes it back unchanged on egress.

```python
from openclaw_gateway.adapters.base import ProtocolAdapter
from openclaw_gateway.canonical_message import CanonicalMessage


class CustomAdapter(ProtocolAdapter):
    async def ingest(self, raw_message: bytes) -> CanonicalMessage:
        ...  # parse your agent's native format

    async def egress(self, canonical: CanonicalMessage) -> bytes:
        ...  # write your agent's native format


adapter = CustomAdapter(agent_id="my_agent", protocol_name="custom")
```

**The router** holds routes that you register by conversation id. `get_route` is a dictionary lookup that raises `ValueError` for an unknown conversation. `check_cycle` uses Tarjan's strongly connected components algorithm to say whether a new delegation (agent A hands work to agent B) would create a loop.

```python
from openclaw_gateway.router import ConversationRouter

router = ConversationRouter()
router.register_route(
    conversation_id="conv_123",
    primary_agent="analyzer",
    fallback_agents=["backup_analyzer"],
    protocol="langchain",
    timeout_ms=30000,
)

route = router.get_route("conv_123", intent="analyze")
print(route.primary, route.fallbacks)             # analyzer ['backup_analyzer']
print(route.next_fallback("analyzer"))             # backup_analyzer
print(router.check_cycle("conv_123", "a", "b"))    # False
```

Nothing in the repository connects these parts into a running server: there is no `Gateway` class, and the router does not call the adapters.

## Reference

### `CanonicalMessage` (`openclaw_gateway/canonical_message.py`)

A Pydantic model. Timestamps are Unix floats, written out as ISO-8601 strings in JSON. `message_id` must be a UUID version 4.

| Field | Values |
|---|---|
| `message_id` | UUID-v4 string |
| `source_agent_id` | the agent that sent it |
| `conversation_id` | conversation identifier |
| `message_type` | `request`, `response` or `state_update` |
| `intent` | `analyze`, `delegate` or `stream_result` |
| `payload` | dict; required keys depend on the intent (below) |
| `metadata` | dict; `protocol_source`, `conversation_chain` and `vector_clock` are filled in if missing |

Required payload keys: `analyze` needs `document_id`, `format`, `size`; `delegate` needs `target_agent`, `task_description`, `deadline`; `stream_result` needs `chunk_index`, `total_chunks`, `data`.

### Modules

| Module | What it provides |
|---|---|
| `adapters/base.py` | `ProtocolAdapter`, the base class |
| `adapters/langchain.py`, `autogpt.py`, `event_stream.py` | the three adapters |
| `router.py` | `ConversationRouter`, `RouteConfig`, `RouteResult` |
| `negotiation.py` | `ProtocolNegotiationManager`, `AgentCapabilities`: pick a protocol from what two agents support |
| `semantic_preserver.py` | `SemanticContextPreserver`: checks that a transformed message still has its intent's required fields |
| `deduplication.py` | `DeduplicationTracker`: remembers processed message ids per conversation |
| `state_coordinator.py` | `StateCoordinator`: per-conversation key-value state with vector clocks, last-write-wins |
| `context_manager.py` | `ConversationContextManager`: conversation contexts and delegation chains |
| `wal.py` | `WAL`: a JSON-lines write-ahead log used by the three above |
| `errors.py` | error classes |
| `cli.py` | `openclaw-gateway` (Typer): `register`, `start`, `status`, `submit` are placeholders with `TODO` bodies; only `version` does anything |

### Tests and docs

`tests/` holds pytest tests for the adapters, router, canonical message and the helper modules; run them with `pytest` after installing. The [documentation site](https://automate-capture.github.io/agent-bridge/) describes the same modules as this README. 11 of the 488 tests fail (measured December 2026); they call methods the current classes lack, or expect adapter behaviour that is not implemented.

## Paper

The repository includes a short paper by the project author, [`paper/AgentBridge-Young2026.pdf`](paper/AgentBridge-Young2026.pdf) (LaTeX source in `paper/main.tex`). It describes this project's design rather than an earlier published method, and its own results section reports only a proof of concept on synthetic messages. No performance figures are recorded in the repository.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licence: [LICENSE](LICENSE).
