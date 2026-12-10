import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
import httpx
from pydantic import BaseModel

from harness.registry import RuleRecord


class ContractResult(BaseModel):
    rule_id: str
    version: int
    statement: str
    passed: bool
    is_schema_error: bool = False
    output: str = ""


class VerificationReport(BaseModel):
    passed: bool
    results: list[ContractResult]
    duration_seconds: float
    failure_evidence: str = ""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def running_app_server(app_dir: Path, timeout_s: float = 10.0) -> Iterator[tuple[str, dict]]:
    """Boot the workspace FastAPI app in an isolated subprocess with APP_ENV=test."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["APP_ENV"] = "test"
    env["PYTHONPATH"] = str(app_dir)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(app_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        deadline = time.time() + timeout_s
        openapi_schema: dict | None = None
        while time.time() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"App server crashed on startup:\n{stderr}")
            try:
                resp = httpx.get(f"{base_url}/openapi.json", timeout=1.0)
                if resp.status_code == 200:
                    openapi_schema = resp.json()
                    break
            except httpx.HTTPError:
                time.sleep(0.15)

        if openapi_schema is None:
            raise TimeoutError(f"App server did not become ready within {timeout_s}s")

        yield base_url, openapi_schema
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_single_contract(contract_path: Path, base_url: str, timeout_s: float = 15.0) -> tuple[bool, bool, str]:
    """Execute one pytest contract file against base_url. Returns (passed, is_schema_error, output)."""
    env = os.environ.copy()
    env["APP_BASE_URL"] = base_url
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(contract_path), "-q", "--tb=short"],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    passed = proc.returncode == 0
    is_schema_error = (not passed) and any(
        marker in output
        for marker in (
            "SyntaxError:",
            "IndentationError:",
            "ImportError:",
            "ModuleNotFoundError:",
            "AttributeError:",
            "KeyError:",
            "NameError:",
            "TypeError:",
            "JSONDecodeError",
            "422",
            "404",
        )
    )
    return passed, is_schema_error, output


def _run_against_url(base_url: str, rules: list[RuleRecord], start_time: float) -> VerificationReport:
    results: list[ContractResult] = []
    evidence_blocks: list[str] = []

    for rule in rules:
        if not rule.contract_path or not Path(rule.contract_path).exists():
            results.append(
                ContractResult(
                    rule_id=rule.rule_id,
                    version=rule.version,
                    statement=rule.statement,
                    passed=False,
                    output=f"Missing contract file: {rule.contract_path}",
                )
            )
            evidence_blocks.append(
                f"Rule {rule.rule_id}:v{rule.version} ({rule.statement}) -> Contract missing."
            )
            continue

        passed, is_schema_error, output = run_single_contract(
            Path(rule.contract_path), base_url
        )
        results.append(
            ContractResult(
                rule_id=rule.rule_id,
                version=rule.version,
                statement=rule.statement,
                passed=passed,
                is_schema_error=is_schema_error,
                output=output,
            )
        )
        if not passed:
            evidence_blocks.append(
                f"Rule {rule.rule_id}:v{rule.version} FAILED\n"
                f"Requirement: {rule.statement}\n"
                f"Observed HTTP/Test Failure:\n{output[-1200:]}"
            )

    all_passed = all(r.passed for r in results)
    return VerificationReport(
        passed=all_passed,
        results=results,
        duration_seconds=round(time.time() - start_time, 3),
        failure_evidence="\n\n---\n\n".join(evidence_blocks),
    )


def verify_contracts(
    app_dir: Path,
    rules: list[RuleRecord],
    base_url: str | None = None,
) -> VerificationReport:
    """Run all provided rules' compiled contracts, reusing base_url or booting app_dir."""
    start = time.time()
    if not rules:
        return VerificationReport(passed=True, results=[], duration_seconds=0.0)

    if base_url is not None:
        return _run_against_url(base_url, rules, start)

    with running_app_server(app_dir) as (live_url, _):
        return _run_against_url(live_url, rules, start)
