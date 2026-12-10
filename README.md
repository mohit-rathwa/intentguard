# IntentGuard — Intent-Aware Verification Harness

IntentGuard is a domain-agnostic verification harness for autonomous coding agents. It distinguishes **intentional business requirement changes** from **accidental regressions** across multi-turn development by maintaining a versioned requirement registry and compiling black-box HTTP contracts directly from each app's `/openapi.json`.

## Core Architecture

- **`harness/registry.py`**: SQLite versioned requirement registry (`PENDING`, `ACTIVE`, `SUPERSEDED`, `RETIRED`, `REJECTED`) bound atomically to Git commits.
- **`harness/intent_resolver.py`**: Structured Pydantic intent classifier (`CREATE`, `MODIFY`, `REMOVE`, `REINFORCE`, `UNRELATED`, `AMBIGUOUS`) with explicit `withdrawn_or_ignored` filtering.
- **`harness/contract_compiler.py`**: Compiles pure black-box `httpx` + `pytest` contracts from `(rule.statement, /openapi.json)` without reading application source code, with automatic schema self-fix on `422`/`KeyError`.
- **`harness/verifier.py`**: Boots the workspace FastAPI app in an isolated `uvicorn` subprocess (`APP_ENV=test`), resets state via `POST /__test__/reset`, and runs protected contracts.
- **`harness/coding_agent.py` & `harness/controller.py`**: Path-jailed 3-tool coding agent (`list_files`, `read_file`, `write_file`) with a bounded 2-retry repair loop and automatic `git reset --hard` rollback on failure.
- **`sample_apps/`**: Two starter apps (`restaurant_pos` and `clinic_booking`) demonstrating domain independence.
- **`eval/`**: 8-turn `Mini-IntentBench` comparing Plain Coding Agent, Static Regression Tests, and IntentGuard against independent ground-truth assertions.
- **`web/`**: Dual-mode dashboard (Benchmark Explorer + Live SSE Playground) in a single-container `Dockerfile`.

## Quick Start

```bash
cd intentguard
pip install -r requirements.txt

# Run unit & integration tests (uses mock LLM/agent for deterministic CI)
python -m pytest -v

# Set your Gemini API key for live benchmark & playground runs
export GEMINI_API_KEY="your-key"

# Run the 8-turn Mini-IntentBench evaluation
python -m eval.benchmark

# Launch the web dashboard
uvicorn web.server:app --reload --port 8000
```

## Future Scope

- Dependency-aware selective verification via Git-diff / AST impact analysis for 50+ rule apps.
- Stateful property-based fuzzing with Hypothesis.
- Automated OpenAPI adapter synthesis for breaking endpoint renames.
- Hardware-level Firecracker/E2B microVM isolation for untrusted multi-tenant execution.
