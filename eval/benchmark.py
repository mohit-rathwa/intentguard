import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
from pydantic import BaseModel

from eval.ground_truth import RESTAURANT_BENCHMARK_TURNS, verify_ground_truth
from harness.coding_agent import CodingAgent
from harness.contract_compiler import ContractCompiler
from harness.controller import IntentGuardController, ensure_git_repo
from harness.intent_resolver import IntentResolver
from harness.llm import GeminiLLMClient
from harness.registry import RequirementRegistry
from harness.verifier import running_app_server, verify_contracts


class TurnEvalRecord(BaseModel):
    turn: int
    prompt: str
    expected_op: str
    resolved_op: Optional[str] = None
    system_status: str
    ground_truth_passed: bool
    ground_truth_failures: list[str]
    repair_attempts: int = 0
    latency_seconds: float
    notes: str = ""


class SystemScorecard(BaseModel):
    system_name: str
    task_completion_rate: float
    false_positive_block_rate: float
    intentional_update_accuracy: Optional[float] = None
    avg_latency_seconds: float
    turns: list[TurnEvalRecord]


def _run_plain_agent(starter_dir: Path) -> SystemScorecard:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ws = Path(tmp) / "app"
        shutil.copytree(starter_dir, ws)
        agent = CodingAgent(ws)
        records: list[TurnEvalRecord] = []

        for t in RESTAURANT_BENCHMARK_TURNS:
            start = time.time()
            print(f"[Plain] Turn {t.turn}/8...", flush=True)
            try:
                agent.run(f"Implement the user request in the FastAPI app:\n{t.prompt}")
                status = "ACCEPTED"
            except Exception as exc:
                status = f"ERROR: {exc}"

            try:
                with running_app_server(ws) as (base_url, _):
                    gt_ok, gt_fail = verify_ground_truth(t.turn, base_url)
            except Exception as exc:
                gt_ok, gt_fail = False, [f"App server failed: {exc}"]

            records.append(
                TurnEvalRecord(
                    turn=t.turn,
                    prompt=t.prompt,
                    expected_op=t.expected_op,
                    system_status=status,
                    ground_truth_passed=gt_ok,
                    ground_truth_failures=gt_fail,
                    latency_seconds=round(time.time() - start, 2),
                    notes=t.notes,
                )
            )

        completion = sum(1 for r in records if r.ground_truth_passed) / len(records)
        avg_lat = sum(r.latency_seconds for r in records) / len(records)
        return SystemScorecard(
            system_name="Plain Coding Agent",
            task_completion_rate=round(completion * 100, 1),
            false_positive_block_rate=0.0,
            avg_latency_seconds=round(avg_lat, 2),
            turns=records,
        )


def _run_static_regression(starter_dir: Path) -> SystemScorecard:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        ws = tmp_path / "app"
        shutil.copytree(starter_dir, ws)
        ensure_git_repo(ws)

        llm = GeminiLLMClient()
        reg = RequirementRegistry(tmp_path / "static_reg.db")
        compiler = ContractCompiler(llm, tmp_path / "static_contracts")
        agent = CodingAgent(ws)

        frozen_rules = []
        records: list[TurnEvalRecord] = []
        false_blocks = 0
        valid_turns = sum(1 for t in RESTAURANT_BENCHMARK_TURNS if t.is_valid_change)

        for t in RESTAURANT_BENCHMARK_TURNS:
            start = time.time()
            print(f"[Static] Turn {t.turn}/8...", flush=True)
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ws, text=True).strip()
            agent.run(f"Implement the user request in the FastAPI app:\n{t.prompt}")

            newly_frozen = None
            if t.turn in (1, 2):
                rec = reg.create_pending_rule(t.prompt, "general", t.turn)
                with running_app_server(ws) as (base_url, schema):
                    cpath = compiler.compile_contract(rec, schema)
                    reg.update_contract_path(rec.rule_id, rec.version, str(cpath))
                    rec.contract_path = str(cpath)
                    newly_frozen = rec
                    frozen_rules.append(rec)
                    report = verify_contracts(ws, frozen_rules, base_url=base_url)
                    if not report.passed:
                        broken = [
                            r for r in report.results
                            if r.rule_id == rec.rule_id and r.is_schema_error
                        ]
                        if broken:
                            compiler.self_fix_schema_error(
                                Path(rec.contract_path), rec, schema, broken[0].output
                            )
                            report = verify_contracts(ws, frozen_rules, base_url=base_url)
            else:
                report = verify_contracts(ws, frozen_rules)

            if report.passed:
                subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
                subprocess.run(["git", "commit", "--allow-empty", "-m", f"Turn {t.turn}"], cwd=ws, check=True)
                status = "COMMITTED"
            else:
                if newly_frozen is not None:
                    frozen_rules.pop()
                subprocess.run(["git", "reset", "--hard", sha], cwd=ws, check=True)
                subprocess.run(["git", "clean", "-fd"], cwd=ws, check=True)
                status = "ROLLED_BACK"
                if t.is_valid_change:
                    false_blocks += 1

            with running_app_server(ws) as (base_url, _):
                gt_ok, gt_fail = verify_ground_truth(t.turn, base_url)

            records.append(
                TurnEvalRecord(
                    turn=t.turn,
                    prompt=t.prompt,
                    expected_op=t.expected_op,
                    system_status=status,
                    ground_truth_passed=gt_ok,
                    ground_truth_failures=gt_fail,
                    latency_seconds=round(time.time() - start, 2),
                    notes=t.notes,
                )
            )

        completion = sum(1 for r in records if r.ground_truth_passed) / len(records)
        fp_rate = (false_blocks / valid_turns) * 100 if valid_turns else 0.0
        avg_lat = sum(r.latency_seconds for r in records) / len(records)
        return SystemScorecard(
            system_name="Agent + Static Regression Tests",
            task_completion_rate=round(completion * 100, 1),
            false_positive_block_rate=round(fp_rate, 1),
            avg_latency_seconds=round(avg_lat, 2),
            turns=records,
        )


def _run_intentguard(starter_dir: Path) -> SystemScorecard:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        ws = tmp_path / "app"
        shutil.copytree(starter_dir, ws)

        llm = GeminiLLMClient()
        reg = RequirementRegistry(tmp_path / "ig_reg.db")
        resolver = IntentResolver(llm)
        compiler = ContractCompiler(llm, tmp_path / "ig_contracts")
        agent = CodingAgent(ws)
        controller = IntentGuardController(ws, reg, resolver, compiler, agent)

        records: list[TurnEvalRecord] = []
        false_blocks = 0
        intent_matches = 0
        valid_turns = sum(1 for t in RESTAURANT_BENCHMARK_TURNS if t.is_valid_change)

        for t in RESTAURANT_BENCHMARK_TURNS:
            start = time.time()
            print(f"[IntentGuard] Turn {t.turn}/8...", flush=True)
            res = controller.process_turn(t.turn, t.prompt)
            resolved_op = res.intent.operations[0].operation.value if res.intent.operations else "NONE"
            if resolved_op == t.expected_op:
                intent_matches += 1
            if res.status == "ROLLED_BACK" and t.is_valid_change:
                false_blocks += 1

            with running_app_server(ws) as (base_url, _):
                gt_ok, gt_fail = verify_ground_truth(t.turn, base_url)

            records.append(
                TurnEvalRecord(
                    turn=t.turn,
                    prompt=t.prompt,
                    expected_op=t.expected_op,
                    resolved_op=resolved_op,
                    system_status=res.status,
                    ground_truth_passed=gt_ok,
                    ground_truth_failures=gt_fail,
                    repair_attempts=res.repair_attempts,
                    latency_seconds=round(time.time() - start, 2),
                    notes=t.notes,
                )
            )

        completion = sum(1 for r in records if r.ground_truth_passed) / len(records)
        fp_rate = (false_blocks / valid_turns) * 100 if valid_turns else 0.0
        intent_acc = (intent_matches / len(records)) * 100
        avg_lat = sum(r.latency_seconds for r in records) / len(records)
        return SystemScorecard(
            system_name="Agent + IntentGuard",
            task_completion_rate=round(completion * 100, 1),
            false_positive_block_rate=round(fp_rate, 1),
            intentional_update_accuracy=round(intent_acc, 1),
            avg_latency_seconds=round(avg_lat, 2),
            turns=records,
        )


def run_all(only: list[str] | None = None) -> dict:
    root = Path(__file__).resolve().parent.parent
    starter_dir = root / "sample_apps" / "restaurant_pos"
    out_path = Path(__file__).resolve().parent / "results.json"

    existing: dict[str, dict] = {}
    if only and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for s in prev.get("systems", []):
            existing[s["system_name"]] = s

    runners = {
        "plain": ("Plain Coding Agent", _run_plain_agent),
        "static": ("Agent + Static Regression Tests", _run_static_regression),
        "intentguard": ("Agent + IntentGuard", _run_intentguard),
    }

    selected = only or list(runners.keys())
    results = {"benchmark": "Mini-IntentBench (8-Turn Restaurant POS)", "systems": []}
    for key in selected:
        name, fn = runners[key]
        existing[name] = fn(starter_dir).model_dump()
        ordered = [
            existing[runners[k][0]]
            for k in ("plain", "static", "intentguard")
            if runners[k][0] in existing
        ]
        results = {
            "benchmark": "Mini-IntentBench (8-Turn Restaurant POS)",
            "systems": ordered,
        }
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results ({len(ordered)}/3 systems) to {out_path}", flush=True)
    return results


if __name__ == "__main__":
    import sys
    only_args = [a for a in sys.argv[1:] if a in ("plain", "static", "intentguard")]
    run_all(only_args or None)
