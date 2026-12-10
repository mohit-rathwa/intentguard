from contextlib import contextmanager
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional
from pydantic import BaseModel


class RuleStatus(str, Enum):
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    RETIRED = "RETIRED"
    AMBIGUOUS = "AMBIGUOUS"
    REJECTED = "REJECTED"


class RuleRecord(BaseModel):
    id: int | None = None
    rule_id: str
    version: int
    category: str
    statement: str
    status: RuleStatus
    supersedes: Optional[str] = None
    contract_path: Optional[str] = None
    source_turn: int
    git_commit: Optional[str] = None
    created_at: str


class RequirementRegistry:
    """Domain-agnostic SQLite versioned business requirement registry."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    status TEXT NOT NULL,
                    supersedes TEXT,
                    contract_path TEXT,
                    source_turn INTEGER NOT NULL,
                    git_commit TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(rule_id, version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_removals (
                    rule_id TEXT PRIMARY KEY,
                    source_turn INTEGER NOT NULL
                )
                """
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RuleRecord:
        return RuleRecord(
            id=row["id"],
            rule_id=row["rule_id"],
            version=row["version"],
            category=row["category"],
            statement=row["statement"],
            status=RuleStatus(row["status"]),
            supersedes=row["supersedes"],
            contract_path=row["contract_path"],
            source_turn=row["source_turn"],
            git_commit=row["git_commit"],
            created_at=row["created_at"],
        )

    def _next_rule_id(self, conn: sqlite3.Connection) -> str:
        row = conn.execute(
            "SELECT rule_id FROM rules ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return "R001"
        max_num = conn.execute(
            "SELECT MAX(CAST(SUBSTR(rule_id, 2) AS INTEGER)) AS m FROM rules"
        ).fetchone()["m"]
        return f"R{(max_num or 0) + 1:03d}"

    def create_pending_rule(
        self,
        statement: str,
        category: str,
        source_turn: int,
        supersedes_rule_id: str | None = None,
        contract_path: str | None = None,
    ) -> RuleRecord:
        """Create a PENDING rule (new rule_id or next version of existing rule_id)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if supersedes_rule_id:
                existing = conn.execute(
                    "SELECT version FROM rules WHERE rule_id = ? ORDER BY version DESC LIMIT 1",
                    (supersedes_rule_id,),
                ).fetchone()
                if not existing:
                    raise ValueError(f"Cannot supersede unknown rule_id: {supersedes_rule_id}")
                rule_id = supersedes_rule_id
                version = existing["version"] + 1
                supersedes_ref = f"{rule_id}:v{existing['version']}"
            else:
                rule_id = self._next_rule_id(conn)
                version = 1
                supersedes_ref = None

            conn.execute(
                """
                INSERT INTO rules (
                    rule_id, version, category, statement, status,
                    supersedes, contract_path, source_turn, git_commit, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    rule_id,
                    version,
                    category,
                    statement,
                    RuleStatus.PENDING.value,
                    supersedes_ref,
                    contract_path,
                    source_turn,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM rules WHERE rule_id = ? AND version = ?",
                (rule_id, version),
            ).fetchone()
            return self._row_to_record(row)

    def stage_removal(self, rule_id: str, source_turn: int) -> None:
        """Mark an active rule for retirement once the turn passes verification."""
        with self._connect() as conn:
            active = conn.execute(
                "SELECT 1 FROM rules WHERE rule_id = ? AND status = ?",
                (rule_id, RuleStatus.ACTIVE.value),
            ).fetchone()
            if not active:
                raise ValueError(f"No active rule found for removal: {rule_id}")
            conn.execute(
                "INSERT OR REPLACE INTO pending_removals (rule_id, source_turn) VALUES (?, ?)",
                (rule_id, source_turn),
            )

    def update_contract_path(self, rule_id: str, version: int, contract_path: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE rules SET contract_path = ? WHERE rule_id = ? AND version = ?",
                (contract_path, rule_id, version),
            )

    def activate_pending(self, git_commit: str) -> list[RuleRecord]:
        """Atomically activate PENDING rules, supersede old versions, and retire staged removals."""
        with self._connect() as conn:
            pending_rows = conn.execute(
                "SELECT * FROM rules WHERE status = ?", (RuleStatus.PENDING.value,)
            ).fetchall()

            for row in pending_rows:
                if row["supersedes"]:
                    conn.execute(
                        "UPDATE rules SET status = ? WHERE rule_id = ? AND status = ?",
                        (RuleStatus.SUPERSEDED.value, row["rule_id"], RuleStatus.ACTIVE.value),
                    )
                conn.execute(
                    "UPDATE rules SET status = ?, git_commit = ? WHERE id = ?",
                    (RuleStatus.ACTIVE.value, git_commit, row["id"]),
                )

            removals = conn.execute("SELECT rule_id FROM pending_removals").fetchall()
            for rem in removals:
                conn.execute(
                    "UPDATE rules SET status = ?, git_commit = ? WHERE rule_id = ? AND status = ?",
                    (RuleStatus.RETIRED.value, git_commit, rem["rule_id"], RuleStatus.ACTIVE.value),
                )
            conn.execute("DELETE FROM pending_removals")

        return self.get_active_rules()

    def reject_pending(self) -> None:
        """Reject all PENDING rules and clear staged removals on verification failure."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE rules SET status = ? WHERE status = ?",
                (RuleStatus.REJECTED.value, RuleStatus.PENDING.value),
            )
            conn.execute("DELETE FROM pending_removals")

    def get_active_rules(self) -> list[RuleRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rules WHERE status = ? ORDER BY rule_id, version",
                (RuleStatus.ACTIVE.value,),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_pending_rules(self) -> list[RuleRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rules WHERE status = ? ORDER BY rule_id, version",
                (RuleStatus.PENDING.value,),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_pending_removals(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT rule_id FROM pending_removals").fetchall()
            return [r["rule_id"] for r in rows]

    def get_all_rules(self) -> list[RuleRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rules ORDER BY id").fetchall()
            return [self._row_to_record(r) for r in rows]
