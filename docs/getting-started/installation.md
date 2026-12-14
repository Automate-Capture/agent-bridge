# Installation

AgentBridge is installed from source. It is not published on PyPI.

```bash
git clone https://github.com/Automate-Capture/agent-bridge.git
cd agent-bridge
pip install -e ".[dev]"
```

The repository is `agent-bridge`; the Python package is `openclaw_gateway` and the command is `openclaw-gateway`.

## Requirements

- Python 3.10 or later.
- Runtime dependencies (from `pyproject.toml`): `pydantic>=2.0`, `typer>=0.9`, `aiohttp>=3.8`, `pyyaml>=6.0`.
- The `dev` extra adds `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff` and `mypy`. The `docs` extra adds `mkdocs-material` and `pymdown-extensions`.

## Check the install

```bash
openclaw-gateway version
```

This prints `openclaw-gateway 0.1.0`.
