# Research Background

## The problem

AI agents are built with different frameworks (LangChain, AutoGPT, custom event streams), and each describes a request in its own message format. Connecting two agents from different frameworks usually means writing a converter for that pair. With N formats, pairwise converters grow as N times N-1; converters through one shared format grow as N.

## The approach in this repository

AgentBridge uses the shared-format approach. One Pydantic model, `CanonicalMessage`, is the shared format. Each framework gets an adapter with two methods, `ingest` (native bytes to `CanonicalMessage`) and `egress` (`CanonicalMessage` to native bytes). The canonical format carries three intents (`analyze`, `delegate`, `stream_result`) and checks the payload fields each intent needs.

Around the format the package has a router with fallback order and cycle detection, a protocol negotiation helper, duplicate detection, vector-clock state and a write-ahead log. See [Architecture](architecture.md) for each module.

## What was and was not measured

- The repository has unit tests for the adapters, router, canonical message and helper modules. The test suite currently has failing tests (see [Contributing](contributing.md)).
- No benchmark, accuracy figure or latency figure is recorded in the repository.
- The only translation exercised is between synthetic messages of the three formats above. The adapters read a fixed JSON shape each; they were not tested against messages captured from running LangChain or AutoGPT agents.
- Earlier versions of this page and of the paper described a translation engine that parses messages into abstract syntax trees and uses bidirectional schema mapping tables. The code does not contain one.

## Related work

Agent frameworks such as AutoGen and CrewAI define their own message passing inside their ecosystems. Agent communication languages such as FIPA-ACL define a message vocabulary for agents. This repository does not compare against either and makes no claim about how it relates to them in practice.
