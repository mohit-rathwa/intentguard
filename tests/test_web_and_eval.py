from fastapi.testclient import TestClient

from eval.ground_truth import RESTAURANT_BENCHMARK_TURNS
from web.server import app


def test_web_dashboard_and_benchmark_api():
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "IntentGuard" in home.text

    bench = client.get("/api/benchmark")
    assert bench.status_code == 200
    data = bench.json()
    assert len(data.get("turns", [])) == len(RESTAURANT_BENCHMARK_TURNS) or len(data.get("systems", [])) > 0

    reset = client.post(
        "/api/playground/reset",
        json={"session_id": "test-session-1", "domain": "clinic_booking"},
    )
    assert reset.status_code == 200
    assert reset.json()["domain"] == "clinic_booking"


def test_playground_requires_api_key_when_unset(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)
    resp = client.post(
        "/api/playground/run",
        json={"session_id": "test-session-2", "domain": "restaurant_pos", "prompt": "Add 10% discount"},
    )
    assert resp.status_code == 400
    assert "GEMINI_API_KEY" in resp.json()["detail"]
