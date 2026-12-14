"""
openclaw-gateway: converts messages between agent frameworks through one canonical format.

The package holds a canonical message type, one adapter per framework (LangChain, AutoGPT,
event stream), a conversation router and some helper modules. It does not contain a running
gateway server: there is no gateway module, so ``Gateway`` below is always ``None``.

Public API:
- Gateway: always None (the module does not exist)
- LangChainAdapter: Adapter for LangChain agent protocol
- AutoGPTAdapter: Adapter for AutoGPT agent protocol
- EventStreamAdapter: Adapter for event-streaming agents
- CanonicalMessage: Standard message format for inter-agent communication
- ConversationContextManager: Context management with LRU eviction and WAL
- DeduplicationTracker: Duplicate message detection and WAL persistence
- ProtocolNegotiationManager: Protocol capability matrix and selection
- StateCoordinator: State coordination with vector clocks and LWW
- SemanticContextPreserver: Semantic intent validation and preservation
- Error classes: OpenclawError, AdapterError, RoutingError, CycleDetectedError, TimeoutError, ValidationError, DuplicateMessageError
"""

__version__ = "0.1.0"

# Import error classes (always available - defined in this package)
from openclaw_gateway.errors import (
    AdapterError,
    CycleDetectedError,
    DuplicateMessageError,
    OpenclawError,
    RoutingError,
    TimeoutError,
    ValidationError,
)

# Lazy imports - these will be available once sibling issues are implemented
try:
    from openclaw_gateway.gateway import Gateway
except ImportError:
    Gateway = None  # type: ignore

try:
    from openclaw_gateway.adapters.langchain import LangChainAdapter
except ImportError:
    LangChainAdapter = None  # type: ignore

try:
    from openclaw_gateway.adapters.autogpt import AutoGPTAdapter
except ImportError:
    AutoGPTAdapter = None  # type: ignore

try:
    from openclaw_gateway.adapters.event_stream import EventStreamAdapter
except ImportError:
    EventStreamAdapter = None  # type: ignore

try:
    from openclaw_gateway.canonical_message import CanonicalMessage
except ImportError:
    CanonicalMessage = None  # type: ignore

try:
    from openclaw_gateway.context_manager import ConversationContextManager, ConversationContext
except ImportError:
    ConversationContextManager = None  # type: ignore
    ConversationContext = None  # type: ignore

try:
    from openclaw_gateway.deduplication import DeduplicationTracker
except ImportError:
    DeduplicationTracker = None  # type: ignore

try:
    from openclaw_gateway.negotiation import (
        AgentCapabilities,
        ProtocolNegotiationManager,
    )
except ImportError:
    AgentCapabilities = None  # type: ignore
    ProtocolNegotiationManager = None  # type: ignore

try:
    from openclaw_gateway.state_coordinator import StateCoordinator
except ImportError:
    StateCoordinator = None  # type: ignore

try:
    from openclaw_gateway.semantic_preserver import SemanticContextPreserver
except ImportError:
    SemanticContextPreserver = None  # type: ignore

__all__ = [
    "__version__",
    "OpenclawError",
    "AdapterError",
    "RoutingError",
    "CycleDetectedError",
    "TimeoutError",
    "ValidationError",
    "DuplicateMessageError",
    "Gateway",
    "LangChainAdapter",
    "AutoGPTAdapter",
    "EventStreamAdapter",
    "CanonicalMessage",
    "ConversationContextManager",
    "ConversationContext",
    "DeduplicationTracker",
    "AgentCapabilities",
    "ProtocolNegotiationManager",
    "StateCoordinator",
    "SemanticContextPreserver",
]
