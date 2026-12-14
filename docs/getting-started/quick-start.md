# Quick Start

This page converts a LangChain tool call into an AutoGPT task and looks up a route. Install the package first ([Installation](installation.md)).

## Convert a message between two formats

An adapter's `ingest` reads its framework's JSON into a `CanonicalMessage`; `egress` writes a `CanonicalMessage` into its framework's JSON. Both are `async` and work on `bytes`.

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

The last line prints an AutoGPT task such as `{"task": {"id": "<uuid>", "description": "doc_001", "format": "pdf", "size": 1048576, "subtasks": []}}`. The `id` is a new UUID on each run.

Input that does not match the adapter's format raises `ValueError`.

## Read an event-stream chunk

```python
import asyncio
import json

from openclaw_gateway.adapters.event_stream import EventStreamAdapter


async def main():
    stream = EventStreamAdapter(agent_id="stream_agent")
    raw = json.dumps(
        {"event": "chunk", "chunk_index": 0, "total_chunks": 2, "data": "hello"}
    ).encode()
    msg = await stream.ingest(raw)
    print(msg.intent, msg.message_type, msg.payload)


asyncio.run(main())
```

This prints `stream_result response {'chunk_index': 0, 'total_chunks': 2, 'data': 'hello'}`.

## Look up a route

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

`get_route` is a dictionary lookup and raises `ValueError` for an unknown conversation. The router does not call the adapters; connecting the two is left to the caller.

## The command line

`openclaw-gateway` has five commands. Only `version` does anything; `register`, `start`, `status` and `submit` print one line and contain a `TODO` for the real behaviour.

```bash
openclaw-gateway --help
openclaw-gateway version
```
