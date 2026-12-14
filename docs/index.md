# AgentBridge

AgentBridge is a Python library that converts messages between the formats used by different AI agent frameworks (LangChain tool calls, AutoGPT tasks, event streams) by way of one shared message format.

!!! note "Status"
    An experimental implementation from the Research Radar pipeline, installed from source. The repository has unit tests and no recorded benchmarks. There is no running gateway server: the `openclaw-gateway` commands `register`, `start`, `status` and `submit` only print a line, and the router does not call the adapters.

![A LangChain tool call named analyze_document is read by LangChainAdapter.ingest into a CanonicalMessage with intent analyze, then written by AutoGPTAdapter.egress as an AutoGPT task with the same document id, format and size.](assets/figures/translate-light.svg)

## What it does

Each framework describes a request differently: a LangChain tool call is a `tool_calls` list, an AutoGPT task is a nested `task` object. AgentBridge gives each framework an *adapter* that reads its format into a `CanonicalMessage` and writes a `CanonicalMessage` back out. Adding a framework means writing one adapter, not one converter per pair.

The package also contains:

- a `ConversationRouter` that looks up the primary agent and the fallback agents registered for a conversation id, and checks whether a new delegation would create a cycle;
- `ProtocolNegotiationManager`, which picks a protocol from what two agents support;
- `SemanticContextPreserver`, which checks that a transformed message keeps its intent and the payload fields that intent needs;
- `DeduplicationTracker`, `StateCoordinator` (per-conversation state with vector clocks, last-write-wins), `ConversationContextManager` and a JSON-lines write-ahead log.

"Semantic" has a narrow meaning here: an adapter reads the function name or task shape into one of three intents (`analyze`, `delegate`, `stream_result`), and `CanonicalMessage` checks that the payload has the fields that intent needs. The router does not look at the intent.

## What it does not do

- It does not parse messages into an abstract syntax tree or use schema mapping tables. Each adapter is hand-written Python that reads one JSON shape.
- It does not run as a gateway: there is no `Gateway` class and no server.
- No translation accuracy, latency or throughput was measured. The repository has no benchmark results.

## Next

[Install it](getting-started/installation.md), then [run the quick start](getting-started/quick-start.md). The [API reference](reference.md) lists each module.
