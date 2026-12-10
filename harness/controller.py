import subprocess
from pathlib import Path
from typing import Callable, Optional, Protocol
from pydantic import BaseModel

from harness.contract_compiler import ContractCompiler
from harness.intent_resolver import IntentOpType, IntentResolutionResult, IntentResolver
from harness.registry import RequirementRegistry, RuleRecord
from harness.verifier import VerificationReport, running_app_server, verify_contracts


class AgentRunner(Protocol):
    def run(self, task_prompt: str) -> str: ...


class TurnResult(BaseModel):
    turn: int
    prompt: str
    status: str  # "COMMITTED" | "AMBIGUOUS" | "ROLLED_BACK"
    intent: IntentResolutionResult
    clarification_question: Optional[str] = None
    repair_attempts: int = 0
    git_commit: Optional[str] = None
    verification: Optional[VerificationReport] = None
    active_rules: list[RuleRecord] = []


EventCallback = Callable[[str, dict], None]


def _git(workspace_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(workspace_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def ensure_git_repo(workspace_dir: Path) -> str:
    if not (workspace_dir / ".git").exists():
        _git(workspace_dir, "init")
        _git(workspace_dir, "config", "user.email", "intentguard@local")
        _git(workspace_dir, "config", "user.name", "IntentGuard")
        _git(workspace_dir, "add", "-A")
        _git(workspace_dir, "commit", "-m", "Initial starter app")
    return _git(workspace_dir, "rev-parse", "HEAD")


class IntentGuardController:
    def __init__(
        self,
        workspace_dir: str | Path,
        registry: RequirementRegistry,
        resolver: IntentResolver,
        compiler: ContractCompiler,
        agent: AgentRunner,
        max_repair_attempts: int = 2,
        on_event: EventCallback | None = None,
    ):
        self.workspace_dir = Path(workspace_dir)
        self.registry = registry
        self.resolver = resolver
        self.compiler = compiler
        self.agent = agent
        self.max_repair_attempts = max_repair_attempts
        self.on_event = on_event or (lambda _stage, _data: None)
        ensure_git_repo(self.workspace_dir)

    def _emit(self, stage: str, **data) -> None:
        self.on_event(stage, data)

    def process_turn(self, turn: int, user_prompt: str) -> TurnResult:
        active_rules = self.registry.get_active_rules()
        intent = self.resolver.resolve(user_prompt, active_rules)
        self._emit(
            "intent_resolved",
            turn=turn,
            operations=[op.model_dump() for op in intent.operations],
            withdrawn=intent.withdrawn_or_ignored,
            reasoning=intent.reasoning,
        )

        # 1. Halt safely on AMBIGUOUS instructions
        for op in intent.operations:
            if op.operation == IntentOpType.AMBIGUOUS:
                self._emit("clarification_needed", question=op.clarification_question)
                return TurnResult(
                    turn=turn,
                    prompt=user_prompt,
                    status="AMBIGUOUS",
                    intent=intent,
                    clarification_question=op.clarification_question
                    or "Could you clarify the exact rule parameters?",
                    active_rules=active_rules,
                )

        # 2. Snapshot Git state before any code edits
        snapshot_sha = _git(self.workspace_dir, "rev-parse", "HEAD")

        # 3. Stage PENDING registry changes
        newly_staged: list[RuleRecord] = []
        removed_ids: set[str] = set()
        for op in intent.operations:
            if op.operation == IntentOpType.CREATE and op.statement:
                rec = self.registry.create_pending_rule(
                    statement=op.statement,
                    category=op.category,
                    source_turn=turn,
                )
                newly_staged.append(rec)
            elif op.operation == IntentOpType.MODIFY and op.target_rule_id and op.statement:
                rec = self.registry.create_pending_rule(
                    statement=op.statement,
                    category=op.category,
                    source_turn=turn,
                    supersedes_rule_id=op.target_rule_id,
                )
                newly_staged.append(rec)
                removed_ids.add(op.target_rule_id)  # superseded version shouldn't run
            elif op.operation == IntentOpType.REMOVE and op.target_rule_id:
                self.registry.stage_removal(op.target_rule_id, source_turn=turn)
                removed_ids.add(op.target_rule_id)

        # 4. Run Coding Agent in path-jailed workspace
        self._emit("agent_editing", turn=turn, prompt=user_prompt)
        self.agent.run(
            f"Implement the following user request in the FastAPI app:\n{user_prompt}"
        )
        self._emit("agent_edited", turn=turn)

        # Rules to verify: all remaining ACTIVE rules + newly staged PENDING rules
        rules_to_verify = [r for r in active_rules if r.rule_id not in removed_ids] + newly_staged

        # 5 & 6. Compile new contracts + run initial verification on a single booted server
        repair_attempts = 0
        if newly_staged:
            with running_app_server(self.workspace_dir) as (base_url, openapi_schema):
                for rec in newly_staged:
                    contract_path = self.compiler.compile_contract(rec, openapi_schema)
                    self.registry.update_contract_path(rec.rule_id, rec.version, str(contract_path))
                    rec.contract_path = str(contract_path)
                    self._emit(
                        "contract_compiled",
                        rule_id=rec.rule_id,
                        version=rec.version,
                        contract_path=str(contract_path),
                    )
                report = verify_contracts(self.workspace_dir, rules_to_verify, base_url=base_url)

                # One-time automatic schema self-fix if a newly compiled contract hit 422/KeyError
                if not report.passed:
                    newly_ids = {(r.rule_id, r.version) for r in newly_staged}
                    schema_broken = [
                        res for res in report.results
                        if (res.rule_id, res.version) in newly_ids and res.is_schema_error
                    ]
                    if schema_broken:
                        for res in schema_broken:
                            rec = next(
                                r for r in newly_staged
                                if r.rule_id == res.rule_id and r.version == res.version
                            )
                            if rec.contract_path:
                                self.compiler.self_fix_schema_error(
                                    Path(rec.contract_path), rec, openapi_schema, res.output
                                )
                        report = verify_contracts(self.workspace_dir, rules_to_verify, base_url=base_url)
        else:
            report = verify_contracts(self.workspace_dir, rules_to_verify)

        self._emit(
            "verification_result",
            turn=turn,
            passed=report.passed,
            attempt=0,
            results=[r.model_dump() for r in report.results],
        )

        while not report.passed and repair_attempts < self.max_repair_attempts:
            repair_attempts += 1
            self._emit("repair_attempt", turn=turn, attempt=repair_attempts)
            repair_prompt = (
                f"Your recent change for '{user_prompt}' failed independent black-box verification.\n"
                f"Fix the application code so all business requirements pass.\n\n"
                f"Failure Evidence:\n{report.failure_evidence}"
            )
            self.agent.run(repair_prompt)
            report = verify_contracts(self.workspace_dir, rules_to_verify)
            self._emit(
                "verification_result",
                turn=turn,
                passed=report.passed,
                attempt=repair_attempts,
                results=[r.model_dump() for r in report.results],
            )

        # 7. Atomic Commit or Rollback
        if report.passed:
            _git(self.workspace_dir, "add", "-A")
            status_out = _git(self.workspace_dir, "status", "--porcelain")
            if status_out:
                _git(self.workspace_dir, "commit", "-m", f"Turn {turn}: {user_prompt[:60]}")
            commit_sha = _git(self.workspace_dir, "rev-parse", "--short", "HEAD")
            updated_active = self.registry.activate_pending(commit_sha)
            self._emit("committed", turn=turn, git_commit=commit_sha)
            return TurnResult(
                turn=turn,
                prompt=user_prompt,
                status="COMMITTED",
                intent=intent,
                repair_attempts=repair_attempts,
                git_commit=commit_sha,
                verification=report,
                active_rules=updated_active,
            )

        _git(self.workspace_dir, "reset", "--hard", snapshot_sha)
        _git(self.workspace_dir, "clean", "-fd")
        self.registry.reject_pending()
        self._emit("rolled_back", turn=turn, snapshot_sha=snapshot_sha[:7])
        return TurnResult(
            turn=turn,
            prompt=user_prompt,
            status="ROLLED_BACK",
            intent=intent,
            repair_attempts=repair_attempts,
            verification=report,
            active_rules=self.registry.get_active_rules(),
        )
