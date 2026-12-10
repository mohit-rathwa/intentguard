import importlib.util
import os
import shutil
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from harness.coding_agent import PathJailError, WorkspaceTools
from harness.contract_compiler import ContractCompiler
from harness.controller import IntentGuardController
from harness.intent_resolver import IntentOpType, IntentResolutionResult, IntentResolver, RuleOperation
from harness.registry import RequirementRegistry, RuleStatus


def _load_app(app_path: Path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    spec = importlib.util.spec_from_file_location("test_app_module", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.app


def test_sample_apps_openapi_and_reset(monkeypatch):
    root = Path(__file__).resolve().parent.parent
    for rel in ("sample_apps/restaurant_pos/main.py", "sample_apps/clinic_booking/main.py"):
        app = _load_app(root / rel, monkeypatch)
        client = TestClient(app)
        assert client.get("/openapi.json").status_code == 200
        assert client.post("/__test__/reset").status_code == 200


def test_registry_lifecycle(tmp_path):
    reg = RequirementRegistry(tmp_path / "reg.db")
    r1 = reg.create_pending_rule("Orders > 1000 get 10% off", "financial", source_turn=1)
    assert r1.rule_id == "R001" and r1.version == 1 and r1.status == RuleStatus.PENDING
    reg.activate_pending("abc1234")

    active = reg.get_active_rules()
    assert len(active) == 1 and active[0].git_commit == "abc1234"

    r1_v2 = reg.create_pending_rule(
        "Orders > 2000 get 15% off", "financial", source_turn=2, supersedes_rule_id="R001"
    )
    assert r1_v2.version == 2 and r1_v2.supersedes == "R001:v1"
    reg.activate_pending("def5678")

    active = reg.get_active_rules()
    assert len(active) == 1 and active[0].version == 2
    all_rules = reg.get_all_rules()
    assert all_rules[0].status == RuleStatus.SUPERSEDED

    reg.stage_removal("R001", source_turn=3)
    reg.activate_pending("999aaaa")
    assert reg.get_active_rules() == []
    assert reg.get_all_rules()[1].status == RuleStatus.RETIRED


def test_workspace_tools_path_jail(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    tools = WorkspaceTools(ws)
    tools.write_file("hello.txt", "world")
    assert tools.read_file("hello.txt") == "world"

    with pytest.raises(PathJailError):
        tools.read_file("../secret.txt")
    with pytest.raises(PathJailError):
        tools.write_file("../escape.py", "bad")


class _MockResolver(IntentResolver):
    def __init__(self, mapping: dict[str, IntentResolutionResult]):
        self.mapping = mapping

    def resolve(self, user_prompt: str, active_rules):
        return self.mapping[user_prompt]


class _MockCompiler(ContractCompiler):
    def __init__(self, contracts_dir: Path):
        self.contracts_dir = contracts_dir
        self.contracts_dir.mkdir(parents=True, exist_ok=True)

    def compile_contract(self, rule, openapi_schema: dict) -> Path:
        target = self.contracts_dir / f"{rule.rule_id}_v{rule.version}.py"
        if "15%" in rule.statement:
            pct, thresh = "0.15", 2000
        else:
            pct, thresh = "0.10", 1000
        target.write_text(
            f'''import os
from decimal import Decimal
import httpx
import pytest

BASE_URL = os.environ["APP_BASE_URL"]

@pytest.fixture(autouse=True)
def reset():
    httpx.post(f"{{BASE_URL}}/__test__/reset", timeout=5.0).raise_for_status()

def test_discount_rule():
    # 3 * 750 = 2250 (above both 1000 and 2000)
    r = httpx.post(f"{{BASE_URL}}/orders", json={{"items": [{{"menu_item_id": 2, "quantity": 3}}]}})
    assert r.status_code == 201
    data = r.json()
    expected = Decimal("2250.00") * (Decimal("1.00") - Decimal("{pct}"))
    assert Decimal(data["final_amount"]) == expected, f"Expected {{expected}}, got {{data['final_amount']}}"
    # Below threshold: 1 * 500 = 500 -> 0 discount
    r2 = httpx.post(f"{{BASE_URL}}/orders", json={{"items": [{{"menu_item_id": 1, "quantity": 1}}]}})
    assert Decimal(r2.json()["final_amount"]) == Decimal("500.00")
''',
            encoding="utf-8",
        )
        return target


class _MockAgent:
    def __init__(self, ws: Path):
        self.ws = ws
        self.calls = 0

    def run(self, task_prompt: str) -> str:
        self.calls += 1
        main_file = self.ws / "main.py"
        code = main_file.read_text(encoding="utf-8")

        if "10%" in task_prompt:
            code = code.replace(
                'discount = Decimal("0.00")',
                'discount = (subtotal * Decimal("0.10")).quantize(Decimal("0.01")) if subtotal > Decimal("1000") else Decimal("0.00")',
            )
            main_file.write_text(code, encoding="utf-8")
        elif "Broken feature" in task_prompt and "Failure Evidence" not in task_prompt:
            # Introduce a silent regression!
            code = code.replace(
                'discount = (subtotal * Decimal("0.10")).quantize(Decimal("0.01")) if subtotal > Decimal("1000") else Decimal("0.00")',
                'discount = Decimal("0.00")',
            )
            main_file.write_text(code, encoding="utf-8")
        elif "Failure Evidence" in task_prompt and "unfixable" not in task_prompt:
            # Repair the regression
            code = code.replace(
                'discount = Decimal("0.00")',
                'discount = (subtotal * Decimal("0.10")).quantize(Decimal("0.01")) if subtotal > Decimal("1000") else Decimal("0.00")',
            )
            main_file.write_text(code, encoding="utf-8")
        elif "15%" in task_prompt:
            code = code.replace('Decimal("0.10")', 'Decimal("0.15")').replace(
                'Decimal("1000")', 'Decimal("2000")'
            )
            main_file.write_text(code, encoding="utf-8")
        elif "unfixable" in task_prompt:
            code = code.replace('Decimal("0.15")', 'Decimal("0.00")')
            main_file.write_text(code, encoding="utf-8")
        return "done"


def test_controller_end_to_end_lifecycle(tmp_path):
    root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "app"
    shutil.copytree(root / "sample_apps" / "restaurant_pos", ws)

    reg = RequirementRegistry(tmp_path / "reg.db")
    resolver = _MockResolver(
        {
            "Add 10% discount above 1000": IntentResolutionResult(
                operations=[
                    RuleOperation(
                        operation=IntentOpType.CREATE,
                        category="financial",
                        statement="Orders above 1000 get 10% discount",
                    )
                ],
                reasoning="New discount rule.",
            ),
            "Broken feature": IntentResolutionResult(
                operations=[RuleOperation(operation=IntentOpType.UNRELATED)],
                reasoning="Unrelated feature.",
            ),
            "Change discount to 15% above 2000": IntentResolutionResult(
                operations=[
                    RuleOperation(
                        operation=IntentOpType.MODIFY,
                        target_rule_id="R001",
                        category="financial",
                        statement="Orders above 2000 get 15% discount",
                    )
                ],
                reasoning="Modifies R001.",
            ),
            "Give loyal customers a better deal": IntentResolutionResult(
                operations=[
                    RuleOperation(
                        operation=IntentOpType.AMBIGUOUS,
                        clarification_question="What exact discount % and loyalty threshold?",
                    )
                ],
                reasoning="Too vague.",
            ),
            "Break it unfixable": IntentResolutionResult(
                operations=[RuleOperation(operation=IntentOpType.UNRELATED)],
                reasoning="Unrelated.",
            ),
        }
    )
    compiler = _MockCompiler(tmp_path / "contracts")
    agent = _MockAgent(ws)
    controller = IntentGuardController(ws, reg, resolver, compiler, agent, max_repair_attempts=2)

    # Turn 1: CREATE
    t1 = controller.process_turn(1, "Add 10% discount above 1000")
    assert t1.status == "COMMITTED"
    assert len(t1.active_rules) == 1 and t1.active_rules[0].version == 1

    # Turn 2: Silent regression caught & repaired in 1 attempt
    t2 = controller.process_turn(2, "Broken feature")
    assert t2.status == "COMMITTED" and t2.repair_attempts == 1

    # Turn 3: MODIFY R001 -> v2
    t3 = controller.process_turn(3, "Change discount to 15% above 2000")
    assert t3.status == "COMMITTED"
    assert len(t3.active_rules) == 1 and t3.active_rules[0].version == 2

    # Turn 4: AMBIGUOUS halts cleanly
    t4 = controller.process_turn(4, "Give loyal customers a better deal")
    assert t4.status == "AMBIGUOUS" and "discount" in (t4.clarification_question or "").lower()

    # Turn 5: Unfixable regression rolls back cleanly
    t5 = controller.process_turn(5, "Break it unfixable")
    assert t5.status == "ROLLED_BACK"
    assert "0.15" in (ws / "main.py").read_text(encoding="utf-8")
