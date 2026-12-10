from pathlib import Path
from pydantic import BaseModel, Field

from harness.llm import DEFAULT_MODEL, GeminiLLMClient, LLMClient


class PathJailError(PermissionError):
    """Raised when the coding agent attempts to access a path outside its workspace."""


class WorkspaceTools:
    """Strictly path-jailed file tools for the autonomous coding agent."""

    def __init__(self, workspace_dir: str | Path):
        self.root = Path(workspace_dir).resolve()

    def _safe_path(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PathJailError(
                f"Access denied: '{rel_path}' escapes workspace '{self.root}'"
            )
        return candidate

    def list_files(self) -> list[str]:
        files: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
                files.append(str(p.relative_to(self.root)).replace("\\", "/"))
        return files

    def read_file(self, path: str) -> str:
        target = self._safe_path(path)
        if not target.exists():
            return f"ERROR: File '{path}' does not exist."
        return target.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> str:
        target = self._safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"OK: Wrote {len(content)} bytes to '{path}'."


class FileEdit(BaseModel):
    path: str = Field(description="Relative path inside the application workspace, e.g. 'main.py'.")
    content: str = Field(description="Complete updated file contents.")


class FileEditsResponse(BaseModel):
    edits: list[FileEdit]
    summary: str


AGENT_SYSTEM_PROMPT = """You are an autonomous Python/FastAPI coding agent working inside a sandboxed application workspace.
You will be given the current workspace files and a task instruction.

Strict Guidelines:
1. Implement the user's request cleanly in FastAPI.
2. Preserve all existing REST API endpoints and the `POST /__test__/reset` hook when `APP_ENV=test`.
3. Never use relative parent paths (`..`) or absolute paths outside the workspace.
4. Output complete, valid Python files in `edits` (never omit existing untouched routes or imports).
5. When modifying monetary logic, preserve `decimal.Decimal` precision with 2 decimal places (`quantize(Decimal("0.01"))`).
"""


class CodingAgent:
    """Path-jailed single-turn structured coding agent (1 LLM call per edit)."""

    def __init__(
        self,
        workspace_dir: str | Path,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        llm: LLMClient | None = None,
    ):
        self.tools = WorkspaceTools(workspace_dir)
        self.llm: LLMClient = llm or GeminiLLMClient(api_key=api_key, model=model)

    def run(self, task_prompt: str) -> str:
        files_snapshot = []
        for rel_path in self.tools.list_files():
            content = self.tools.read_file(rel_path)
            files_snapshot.append(f"### FILE: {rel_path}\n```python\n{content}\n```")

        prompt = (
            "Current Workspace Files:\n"
            + "\n\n".join(files_snapshot)
            + f"\n\nTask:\n{task_prompt}\n\n"
            "Return the updated file edits required to fulfill the task."
        )
        res = self.llm.generate_structured(
            prompt=prompt,
            response_schema=FileEditsResponse,
            system_instruction=AGENT_SYSTEM_PROMPT,
        )
        for edit in res.edits:
            self.tools.write_file(edit.path, edit.content)
        return res.summary
