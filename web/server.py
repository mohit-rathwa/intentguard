import json
import os
import queue
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from eval.ground_truth import RESTAURANT_BENCHMARK_TURNS
from harness.coding_agent import CodingAgent
from harness.contract_compiler import ContractCompiler
from harness.controller import IntentGuardController
from harness.intent_resolver import IntentResolver
from harness.llm import GeminiLLMClient
from harness.registry import RequirementRegistry

ROOT_DIR = Path(__file__).resolve().parent.parent
SESSIONS_ROOT = Path(tempfile.gettempdir()) / "intentguard_sessions"
SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="IntentGuard Harness & Dashboard", version="1.0.0")

# Track per-session turn counters & metadata
_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, dict] = {}


class PlaygroundRunRequest(BaseModel):
    session_id: Optional[str] = None
    domain: str = "restaurant_pos"  # "restaurant_pos" | "clinic_booking"
    prompt: str
    api_key: Optional[str] = None


class PlaygroundResetRequest(BaseModel):
    session_id: str
    domain: str = "restaurant_pos"


def _get_or_init_session(session_id: str, domain: str) -> dict:
    if domain not in ("restaurant_pos", "clinic_booking"):
        raise HTTPException(status_code=400, detail="Unsupported domain")

    with _SESSION_LOCK:
        if session_id in _SESSIONS and _SESSIONS[session_id]["domain"] == domain:
            return _SESSIONS[session_id]

        sess_dir = SESSIONS_ROOT / session_id
        if sess_dir.exists():
            shutil.rmtree(sess_dir, ignore_errors=True)
        sess_dir.mkdir(parents=True, exist_ok=True)

        ws_dir = sess_dir / "app"
        shutil.copytree(ROOT_DIR / "sample_apps" / domain, ws_dir)

        state = {
            "session_id": session_id,
            "domain": domain,
            "workspace_dir": ws_dir,
            "registry_path": sess_dir / "registry.db",
            "contracts_dir": sess_dir / "contracts",
            "turn": 0,
        }
        _SESSIONS[session_id] = state
        return state


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    html_path = Path(__file__).resolve().parent / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/benchmark")
def get_benchmark():
    results_path = ROOT_DIR / "eval" / "results.json"
    if results_path.exists():
        return json.loads(results_path.read_text(encoding="utf-8"))
    return {
        "status": "not_run",
        "benchmark": "Mini-IntentBench (8-Turn Restaurant POS)",
        "turns": [t.model_dump() for t in RESTAURANT_BENCHMARK_TURNS],
        "systems": [],
    }


@app.post("/api/playground/reset")
def reset_playground(req: PlaygroundResetRequest):
    with _SESSION_LOCK:
        _SESSIONS.pop(req.session_id, None)
    state = _get_or_init_session(req.session_id, req.domain)
    return {"status": "reset", "session_id": state["session_id"], "domain": state["domain"]}


@app.post("/api/playground/run")
def run_playground_turn(req: PlaygroundRunRequest):
    session_id = req.session_id or str(uuid.uuid4())
    api_key = req.api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="No GEMINI_API_KEY configured on server. Please provide an API key in the UI.",
        )

    state = _get_or_init_session(session_id, req.domain)
    state["turn"] += 1
    turn_num = state["turn"]

    event_queue: queue.Queue[tuple[str, dict] | None] = queue.Queue()

    def on_event(stage: str, data: dict) -> None:
        event_queue.put((stage, data))

    def worker() -> None:
        try:
            llm = GeminiLLMClient(api_key=api_key)
            reg = RequirementRegistry(state["registry_path"])
            resolver = IntentResolver(llm)
            compiler = ContractCompiler(llm, state["contracts_dir"])
            agent = CodingAgent(state["workspace_dir"], api_key=api_key)
            controller = IntentGuardController(
                workspace_dir=state["workspace_dir"],
                registry=reg,
                resolver=resolver,
                compiler=compiler,
                agent=agent,
                on_event=on_event,
            )
            result = controller.process_turn(turn_num, req.prompt)
            event_queue.put(("done", result.model_dump()))
        except Exception as exc:
            event_queue.put(("error", {"message": str(exc)}))
        finally:
            event_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def sse_stream():
        yield f"event: session\ndata: {json.dumps({'session_id': session_id, 'turn': turn_num})}\n\n"
        while True:
            item = event_queue.get()
            if item is None:
                break
            stage, payload = item
            yield f"event: {stage}\ndata: {json.dumps(payload, default=str)}\n\n"

    return StreamingResponse(sse_stream(), media_type="text/event-stream")
