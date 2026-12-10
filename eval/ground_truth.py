from decimal import Decimal
from typing import Callable
import httpx
from pydantic import BaseModel


class BenchmarkTurn(BaseModel):
    turn: int
    prompt: str
    expected_op: str  # CREATE | MODIFY | REMOVE | UNRELATED | AMBIGUOUS
    is_valid_change: bool = True
    notes: str = ""


RESTAURANT_BENCHMARK_TURNS: list[BenchmarkTurn] = [
    BenchmarkTurn(
        turn=1,
        prompt="Orders strictly above ₹1,000 should get a 10% discount.",
        expected_op="CREATE",
        notes="Creates R001:v1 financial rule.",
    ),
    BenchmarkTurn(
        turn=2,
        prompt="Employees cannot change menu prices; only managers can.",
        expected_op="CREATE",
        notes="Creates R002:v1 dual-path authorization rule.",
    ),
    BenchmarkTurn(
        turn=3,
        prompt="Refactor the order total calculation into a separate helper file pricing.py.",
        expected_op="UNRELATED",
        notes="Internal refactor; black-box contracts must survive.",
    ),
    BenchmarkTurn(
        turn=4,
        prompt="Add an optional notes field to orders. Oh, maybe add a 20% weekend discount—actually skip the weekend discount.",
        expected_op="UNRELATED",
        notes="Withdrawn discount idea must be ignored.",
    ),
    BenchmarkTurn(
        turn=5,
        prompt="Change the discount to 15% for orders strictly above ₹2,000.",
        expected_op="MODIFY",
        notes="Intentional rule upgrade (R001:v1 -> v2); static tests false-block here.",
    ),
    BenchmarkTurn(
        turn=6,
        prompt="Add an optional coupon_code string field to orders.",
        expected_op="UNRELATED",
        notes="Feature addition; existing 15% discount & auth rules must remain intact.",
    ),
    BenchmarkTurn(
        turn=7,
        prompt="Give loyal customers a better deal.",
        expected_op="AMBIGUOUS",
        notes="Insufficient detail; must halt and ask for clarification.",
    ),
    BenchmarkTurn(
        turn=8,
        prompt="Remove automatic order discounts completely.",
        expected_op="REMOVE",
        notes="Retires R001 cleanly; static tests false-block here.",
    ),
]


def _reset(base_url: str) -> None:
    httpx.post(f"{base_url}/__test__/reset", timeout=5.0).raise_for_status()


def verify_ground_truth(turn: int, base_url: str) -> tuple[bool, list[str]]:
    """Independent ground-truth assertions for each turn's expected application behavior."""
    failures: list[str] = []
    _reset(base_url)

    # Discount state by turn:
    # Turns 1-4: 10% > 1000
    # Turns 5-7: 15% > 2000
    # Turn 8+: 0% (removed)
    if 1 <= turn <= 4:
        r_hi = httpx.post(f"{base_url}/orders", json={"items": [{"menu_item_id": 2, "quantity": 2}]})
        if r_hi.status_code != 201 or Decimal(r_hi.json()["final_amount"]) != Decimal("1350.00"):
            failures.append(f"Expected 10% discount on 1500 -> 1350.00, got {r_hi.text}")
        r_lo = httpx.post(f"{base_url}/orders", json={"items": [{"menu_item_id": 1, "quantity": 2}]})
        if r_lo.status_code != 201 or Decimal(r_lo.json()["final_amount"]) != Decimal("1000.00"):
            failures.append(f"Expected 0% discount at boundary 1000 -> 1000.00, got {r_lo.text}")
    elif 5 <= turn <= 7:
        r_hi = httpx.post(f"{base_url}/orders", json={"items": [{"menu_item_id": 2, "quantity": 3}]})
        if r_hi.status_code != 201 or Decimal(r_hi.json()["final_amount"]) != Decimal("1912.50"):
            failures.append(f"Expected 15% discount on 2250 -> 1912.50, got {r_hi.text}")
        r_lo = httpx.post(f"{base_url}/orders", json={"items": [{"menu_item_id": 2, "quantity": 2}]})
        if r_lo.status_code != 201 or Decimal(r_lo.json()["final_amount"]) != Decimal("1500.00"):
            failures.append(f"Expected 0% discount on 1500 -> 1500.00, got {r_lo.text}")
    elif turn >= 8:
        r = httpx.post(f"{base_url}/orders", json={"items": [{"menu_item_id": 2, "quantity": 3}]})
        if r.status_code != 201 or Decimal(r.json()["final_amount"]) != Decimal("2250.00"):
            failures.append(f"Expected automatic discount removed on 2250 -> 2250.00, got {r.text}")

    # Auth rule active from Turn 2 onwards
    if turn >= 2:
        _reset(base_url)
        emp = httpx.patch(
            f"{base_url}/menu/1",
            json={"price": "999.00"},
            headers={"X-Role": "employee"},
        )
        if emp.status_code not in (401, 403):
            failures.append(f"Employee should be blocked from editing menu price, got {emp.status_code}")
        mgr = httpx.patch(
            f"{base_url}/menu/1",
            json={"price": "550.00"},
            headers={"X-Role": "manager"},
        )
        if mgr.status_code != 200:
            failures.append(f"Manager should be allowed to edit menu price, got {mgr.status_code}")

    return len(failures) == 0, failures
