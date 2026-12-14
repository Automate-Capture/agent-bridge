# Architecture

The package `openclaw_gateway` is a set of independent parts around one message type. Nothing in the repository wires them into a running server.

![A LangChain tool call is read by LangChainAdapter.ingest into a CanonicalMessage, then written by AutoGPTAdapter.egress as an AutoGPT task.](assets/figures/translate-light.svg)

## Message flow that exists in the code

```mermaid
graph LR
    A[LangChain JSON] -->|LangChainAdapter.ingest| C[CanonicalMessage]
    B[AutoGPT JSON] -->|AutoGPTAdapter.ingest| C
    E[Event-stream JSON] -->|EventStreamAdapter.ingest| C
    C -->|LangChainAdapter.egress| A2[LangChain JSON]
    C -->|AutoGPTAdapter.egress| B2[AutoGPT JSON]
    C -->|EventStreamAdapter.egress| E2[Event-stream JSON]
```

An adapter subclasses `ProtocolAdapter` and implements two async methods. When a message came from the same framework, the adapter keeps the original (`tool_calls` or the AutoGPT task) in `metadata` and writes it back unchanged on egress. Adapters raise `ValueError` for input that does not parse.

## Modules

| Module | Role |
| :--- | :--- |
| `canonical_message.py` | `CanonicalMessage`, a Pydantic model. Checks that `message_id` is a UUID version 4 and that the payload has the fields its intent needs. |
| `adapters/base.py` | `ProtocolAdapter`, the abstract base class. |
| `adapters/langchain.py`, `autogpt.py`, `event_stream.py` | The three adapters. |
| `router.py` | `ConversationRouter`: routes registered by conversation id, fallback order, and cycle detection with Tarjan's strongly connected components algorithm. It never calls an adapter. |
| `negotiation.py` | `ProtocolNegotiationManager`: picks a protocol from the capabilities two agents advertise. |
| `semantic_preserver.py` | `SemanticContextPreserver`: compares two messages' intent and required payload fields. |
| `deduplication.py` | `DeduplicationTracker`: remembers processed message ids per conversation. |
| `state_coordinator.py` | `StateCoordinator`: key-value state per conversation with vector clocks and last-write-wins. |
| `context_manager.py` | `ConversationContextManager`: conversation contexts and delegation chains. |
| `wal.py` | `WAL`: a JSON-lines write-ahead log used by the three modules above. Its default path is `/var/lib/openclaw/gateway.wal`. |
| `errors.py` | Error classes (`OpenclawError` and subclasses). The package defines them; no module raises them yet. |
| `cli.py` | The `openclaw-gateway` Typer app. Only `version` is implemented. |

## What is not here

The package docstring mentions a `Gateway` class; the module `openclaw_gateway.gateway` does not exist, so `openclaw_gateway.Gateway` is `None`. There is no message translation engine, no abstract-syntax-tree transformation and no schema mapping tables. Several tests in `tests/` call methods that the current classes do not have (for example `get_or_create_context`); see [Contributing](contributing.md).
