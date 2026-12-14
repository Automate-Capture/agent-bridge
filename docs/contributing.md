# Contributing

Thank you for your interest in contributing to AgentBridge!

## Development Setup

```bash
git clone https://github.com/Automate-Capture/agent-bridge.git
cd agent-bridge
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/
```

With the `dev` extra installed, 11 tests fail and 477 pass (measured December 2026). Seven of the failures call methods the current classes do not have (for example `ConversationContextManager.get_or_create_context`), three expect behaviour the adapters and `ProtocolAdapter` do not implement, and one asserts that `pyproject.toml` uses setuptools while it uses hatchling. Fixing or removing these tests is open work.

## Code Style

- Follow PEP 8 conventions
- Add type hints to all function signatures
- Write docstrings (Google style) for public functions
- Include unit tests for new functionality

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes with tests
4. Run the test suite: `pytest tests/`
5. Commit with a descriptive message
6. Push and open a Pull Request

## Reporting Issues

Please include:
- Description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
