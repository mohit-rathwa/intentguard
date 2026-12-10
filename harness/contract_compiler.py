import json
import re
from pathlib import Path
from pydantic import BaseModel, Field

from harness.llm import LLMClient
from harness.registry import RuleRecord


class CompiledContract(BaseModel):
    test_code: str = Field(
        description="Complete, standalone pytest file using httpx against os.environ['APP_BASE_URL']."
    )
    summary: str = Field(
        description="One-line summary of what the black-box contract verifies."
    )


COMPILER_SYSTEM_PROMPT = """You are IntentGuard's Black-Box Behavioral Contract Compiler.
Given a single business requirement statement and the target application's OpenAPI schema (/openapi.json),
generate a standalone pytest file that verifies the requirement purely through HTTP calls.

Strict Requirements:
1. NEVER import application code. Always include `import os`, `import httpx`, `import pytest`, and `from decimal import Decimal` (or `datetime`/`timezone` if working with timestamps). Use `BASE_URL = os.environ["APP_BASE_URL"]`.
2. Include an autouse pytest fixture that calls `httpx.post(f"{BASE_URL}/__test__/reset", timeout=5.0)` before each test so every test starts with clean seeded state.
3. Inspect the provided OpenAPI paths, request bodies, headers, and response schemas carefully so field names and types match exactly.
4. Do NOT guess seeded item IDs, doctor IDs, or prices—first query the app's GET list endpoint (e.g., `GET /menu`, `GET /doctors`) inside the test to discover valid seeded IDs, exact prices, and available stock. Put separate threshold test cases (e.g. at/below boundary vs strictly above threshold) in separate `def test_...()` functions so `/__test__/reset` restores stock cleanly between cases. For order/threshold tests, vary `quantity` (within stock) or combine items using existing seeded prices instead of calling `PATCH` on catalog/menu prices (so tests stay decoupled from authorization rules!).
5. For threshold/numeric rules (e.g., > 1000, < 24h), test BOTH below-or-equal boundary (e.g. exact threshold with 0 discount) AND strictly above-threshold cases. Check exact response schema keys from OpenAPI (e.g. `final_amount`, `discount`, `subtotal`). Use `Decimal` for money assertions.
6. For role/permission rules, test BOTH the forbidden role (asserting 403/401 AND that a subsequent GET shows state is unchanged) AND the permitted role (asserting 2xx and state updated).
7. Make test function names descriptive (`test_...`) and write clear assertion failure messages showing expected vs observed values.
8. Output valid Python code only in `test_code`.
"""


def _strip_code_fences(code: str) -> str:
    cleaned = code.strip()
    cleaned = re.sub(r"^```(?:python)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip() + "\n"


class ContractCompiler:
    def __init__(self, llm: LLMClient, contracts_dir: str | Path):
        self.llm = llm
        self.contracts_dir = Path(contracts_dir)
        self.contracts_dir.mkdir(parents=True, exist_ok=True)

    def compile_contract(self, rule: RuleRecord, openapi_schema: dict) -> Path:
        prompt = (
            f"Business Requirement ({rule.rule_id} v{rule.version}, category={rule.category}):\n"
            f"{rule.statement}\n\n"
            f"Application OpenAPI Schema:\n{json.dumps(openapi_schema, indent=2)}\n\n"
            "Generate the standalone black-box pytest contract."
        )
        result = self.llm.generate_structured(
            prompt=prompt,
            response_schema=CompiledContract,
            system_instruction=COMPILER_SYSTEM_PROMPT,
        )
        code = _strip_code_fences(result.test_code)
        target_path = self.contracts_dir / f"{rule.rule_id}_v{rule.version}.py"
        target_path.write_text(code, encoding="utf-8")
        return target_path

    def self_fix_schema_error(
        self,
        contract_path: Path,
        rule: RuleRecord,
        openapi_schema: dict,
        error_output: str,
    ) -> Path:
        """Fix 422/KeyError schema mismatches against /openapi.json without weakening assertions."""
        current_code = contract_path.read_text(encoding="utf-8")
        prompt = (
            f"The compiled black-box contract for {rule.rule_id} v{rule.version} failed due to a request/response schema mismatch.\n"
            f"Rule statement (DO NOT weaken assertions): {rule.statement}\n\n"
            f"Error output:\n{error_output}\n\n"
            f"Current contract code:\n```python\n{current_code}\n```\n\n"
            f"Live OpenAPI Schema:\n{json.dumps(openapi_schema, indent=2)}\n\n"
            "Fix only the HTTP request payload/headers/URLs or response key lookups to match the OpenAPI schema."
        )
        result = self.llm.generate_structured(
            prompt=prompt,
            response_schema=CompiledContract,
            system_instruction=COMPILER_SYSTEM_PROMPT,
        )
        code = _strip_code_fences(result.test_code)
        contract_path.write_text(code, encoding="utf-8")
        return contract_path
