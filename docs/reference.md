# API Reference

All names below are in the `openclaw_gateway` package. Signatures are taken from the source.

## `canonical_message`

### `CanonicalMessage`

A Pydantic model. Timestamps are Unix floats, written as ISO-8601 strings in JSON.

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `message_id` | `str` | UUID version 4; anything else is rejected |
| `source_agent_id` | `str` | the agent that sent the message |
| `conversation_id` | `str` | conversation identifier |
| `message_type` | `"request"`, `"response"` or `"state_update"` | |
| `intent` | `"analyze"`, `"delegate"` or `"stream_result"` | |
| `payload` | `dict` | required keys depend on the intent |
| `metadata` | `dict` | `protocol_source`, `conversation_chain` and `vector_clock` are filled in if missing |
| `timestamp_utc` | `float` | defaults to the current time |

Required payload keys: `analyze` needs `document_id`, `format`, `size`; `delegate` needs `target_agent`, `task_description`, `deadline`; `stream_result` needs `chunk_index`, `total_chunks`, `data`. A payload missing one fails validation.

## `adapters`

### `ProtocolAdapter` (`adapters.base`)

Abstract base class. `ProtocolAdapter(agent_id: str, protocol_name: str)`; both must be non-empty or `ValueError` is raised. Subclasses implement:

- `async ingest(raw_message: bytes) -> CanonicalMessage`
- `async egress(canonical: CanonicalMessage) -> bytes`

Properties: `agent_id`, `protocol_name`.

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

### `LangChainAdapter`, `AutoGPTAdapter`, `EventStreamAdapter`

Each takes `agent_id` (default `"langchain_agent"`, `"autogpt_agent"`, `"event_stream_agent"`) and implements `ingest` and `egress`.

| Adapter | Reads | Intent it produces |
| :--- | :--- | :--- |
| `LangChainAdapter` | `{"tool_calls": [{"id", "function", "arguments"}]}` | from the function name |
| `AutoGPTAdapter` | `{"task": {"id", "description", "subtasks"}}` | from the task shape |
| `EventStreamAdapter` | `{"event", "chunk_index", "total_chunks", "data"}` | `stream_result` |

Input that does not parse or lacks a required field raises `ValueError`.

## `router`

- `RouteConfig(primary_agent, fallback_agents=[], protocol="langchain", timeout_ms=30000)`
- `RouteResult`: `primary`, `fallbacks`, `protocol`, `timeout_ms`, `conversation_id`, and `next_fallback(failed_agent) -> Optional[str]`.
- `ConversationRouter(context_manager=None)`:
    - `register_route(conversation_id, primary_agent, fallback_agents, protocol="langchain", timeout_ms=30000)`
    - `get_route(conversation_id, intent) -> RouteResult`: a dictionary lookup; `ValueError` for an unknown conversation. The intent is not used to choose the route.
    - `check_cycle(conversation_id, from_agent, to_agent) -> bool`: whether adding the delegation would create a cycle (Tarjan's strongly connected components).
    - `add_delegation(conversation_id, from_agent, to_agent)` and `topological_sort()`.

## Helper modules

| Class | Module | Methods |
| :--- | :--- | :--- |
| `ProtocolNegotiationManager`, `AgentCapabilities(agent_id, supported_protocols)` | `negotiation` | `register_capabilities`, `select_protocol(source_agent_id, target_agent_id, preferred_protocol=None) -> str`, `get_compatibility_score` |
| `SemanticContextPreserver` | `semantic_preserver` | `validate(original, transformed) -> bool`, `compute_confidence`, `extract_intent` |
| `DeduplicationTracker` | `deduplication` | `is_duplicate`, `mark_processed`, `get_processed_count`, `clear_conversation`, `recover_from_wal` |
| `StateCoordinator(wal_path=...)` | `state_coordinator` | `set(conversation_id, key, value, agent_id, vector_clock=None)`, `get`, `get_vector_clock`, `subscribe`, `recover_from_wal` |
| `ConversationContextManager(max_conversations=1000, wal_path=...)` | `context_manager` | `create_context`, `get_context`, `add_to_chain`, `remove_from_chain`, `update_status`, `update_state_snapshot`, `recover_from_wal` |
| `WAL(wal_path=...)` | `wal` | `write`, `read_all`, `clear`, `get_entries_for_component` |

The default `wal_path` is `/var/lib/openclaw/gateway.wal`; pass a path you can write to.

## `errors`

`OpenclawError` is the base class. Subclasses: `AdapterError`, `RoutingError`, `CycleDetectedError` (a `RoutingError`), `TimeoutError`, `ValidationError`, `DuplicateMessageError`. The classes are defined and exported, but no module in the package raises them yet.

## `cli`

The `openclaw-gateway` command (a Typer app, `openclaw_gateway.cli:app`).

| Command | Behaviour |
| :--- | :--- |
| `version` (also `--version`) | prints `openclaw-gateway 0.1.0` |
| `register --agent-id --protocol --endpoint` | prints one line; `TODO` in the code |
| `start [--port] [--config] [--log-level]` | prints one line; `TODO` in the code |
| `status --conversation-id` | prints one line; `TODO` in the code |
| `submit --workflow-file [--gateway-url]` | prints one line; `TODO` in the code |
