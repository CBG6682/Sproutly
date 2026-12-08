"""SQLite-backed session persistence and atomic round rollback for Sproutly."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from Sproutly.Core.schemas import LabelAssignment, LabelMode, RoundSummary, TaskType


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Persistent SQLite store for annotation sessions, round logs, and rollbacks."""

    def __init__(self, db_path: str | Path) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._active_session_id: str | None = None
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            with self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        task_type TEXT NOT NULL,
                        label_mode TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        current_round INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS assignments (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        round_idx INTEGER NOT NULL,
                        sample_id TEXT NOT NULL,
                        labels_json TEXT NOT NULL,
                        source TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        status TEXT NOT NULL,
                        FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
                        UNIQUE(session_id, round_idx, sample_id)
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_assignments_session_round
                    ON assignments (session_id, round_idx, sample_id);
                    """
                )
                self._conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_assignments_session_sample_round
                    ON assignments (session_id, sample_id, round_idx);
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rounds (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        round_idx INTEGER NOT NULL,
                        accepted_count INTEGER NOT NULL,
                        unknown_count INTEGER NOT NULL,
                        review_count INTEGER NOT NULL,
                        audit_error_rate REAL NOT NULL,
                        rolled_back INTEGER NOT NULL,
                        tau_sim_used REAL NOT NULL,
                        coverage REAL NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
                        UNIQUE(session_id, round_idx)
                    );
                    """
                )

    def _resolve_session_id(self, session_id: str | None) -> str:
        with self._lock:
            sid = session_id or self._active_session_id
            if not sid:
                raise ValueError("No active session. Call create_session() or pass session_id explicitly.")
            row = self._conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?;",
                (sid,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Session '{sid}' does not exist in SessionStore.")
            return sid

    def create_session(
        self,
        task_type: TaskType | str = TaskType.IMAGE_CLS,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        config: Any | None = None,
        session_id: str | None = None,
    ) -> str:
        """Create a new annotation session and set it as active."""
        sid = session_id or uuid.uuid4().hex
        task_val = task_type.value if isinstance(task_type, TaskType) else str(task_type)
        mode_val = label_mode.value if isinstance(label_mode, LabelMode) else str(label_mode)

        if config is None:
            cfg_dict: dict[str, Any] = {}
        elif hasattr(config, "to_dict"):
            cfg_dict = config.to_dict()
        elif isinstance(config, dict):
            cfg_dict = config
        else:
            raise TypeError("config must be None, a dict, or provide to_dict().")

        now = _utc_now_iso()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, task_type, label_mode, config_json,
                        current_round, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 0, ?, ?);
                    """,
                    (sid, task_val, mode_val, json.dumps(cfg_dict, sort_keys=True), now, now),
                )
            self._active_session_id = sid
        return sid

    def set_active_session(self, session_id: str) -> None:
        """Switch the active session pointer to an existing session_id."""
        with self._lock:
            self._resolve_session_id(session_id)
            self._active_session_id = session_id

    def save_assignments(
        self,
        round_idx: int,
        assignments: Sequence[LabelAssignment],
        session_id: str | None = None,
    ) -> int:
        """Persist assignments for a round inside an atomic SQLite transaction."""
        if round_idx < 0:
            raise ValueError("round_idx must be >= 0.")

        rows = [
            (
                "",
                int(round_idx),
                item.sample_id,
                json.dumps(list(item.labels)),
                item.source,
                float(item.confidence),
                item.status,
            )
            for item in assignments
        ]

        with self._lock:
            sid = self._resolve_session_id(session_id)
            now = _utc_now_iso()
            bound_rows = [(sid, *r[1:]) for r in rows]
            with self._conn:
                if bound_rows:
                    self._conn.executemany(
                        """
                        INSERT OR REPLACE INTO assignments (
                            session_id, round_idx, sample_id, labels_json,
                            source, confidence, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        bound_rows,
                    )
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET current_round = MAX(current_round, ?), updated_at = ?
                    WHERE session_id = ?;
                    """,
                    (int(round_idx), now, sid),
                )
            return len(bound_rows)

    def log_round(
        self,
        summary: RoundSummary,
        session_id: str | None = None,
    ) -> None:
        """Upsert a RoundSummary record in the session log."""
        with self._lock:
            sid = self._resolve_session_id(session_id)
            now = _utc_now_iso()
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO rounds (
                        session_id, round_idx, accepted_count, unknown_count,
                        review_count, audit_error_rate, rolled_back,
                        tau_sim_used, coverage, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, round_idx) DO UPDATE SET
                        accepted_count = excluded.accepted_count,
                        unknown_count = excluded.unknown_count,
                        review_count = excluded.review_count,
                        audit_error_rate = excluded.audit_error_rate,
                        rolled_back = excluded.rolled_back,
                        tau_sim_used = excluded.tau_sim_used,
                        coverage = excluded.coverage,
                        created_at = excluded.created_at;
                    """,
                    (
                        sid,
                        int(summary.round_idx),
                        int(summary.accepted_count),
                        int(summary.unknown_count),
                        int(summary.review_count),
                        float(summary.audit_error_rate),
                        1 if summary.rolled_back else 0,
                        float(summary.tau_sim_used),
                        float(summary.coverage),
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET current_round = MAX(current_round, ?), updated_at = ?
                    WHERE session_id = ?;
                    """,
                    (int(summary.round_idx), now, sid),
                )

    def _fetch_assignments_for_round(self, sid: str, max_round: int) -> dict[str, LabelAssignment]:
        # Select the highest round_idx row per sample_id within max_round.
        rows = self._conn.execute(
            """
            SELECT a.sample_id, a.labels_json, a.source, a.round_idx, a.confidence, a.status
            FROM assignments a
            INNER JOIN (
                SELECT sample_id, MAX(round_idx) AS max_round
                FROM assignments
                WHERE session_id = ? AND round_idx <= ?
                GROUP BY sample_id
            ) latest
            ON a.sample_id = latest.sample_id AND a.round_idx = latest.max_round
            WHERE a.session_id = ?
            ORDER BY a.sample_id ASC;
            """,
            (sid, max_round, sid),
        ).fetchall()

        result: dict[str, LabelAssignment] = {}
        for row in rows:
            result[row["sample_id"]] = LabelAssignment(
                sample_id=row["sample_id"],
                labels=json.loads(row["labels_json"]),
                source=row["source"],
                round_idx=int(row["round_idx"]),
                confidence=float(row["confidence"]),
                status=row["status"],
            )
        return result

    def rollback_to_round(
        self,
        round_idx: int,
        session_id: str | None = None,
    ) -> dict[str, LabelAssignment]:
        """Atomically revert assignments beyond round_idx and mark affected rounds rolled back."""
        if round_idx < 0:
            raise ValueError("Rollback target round_idx must be >= 0.")
        with self._lock:
            target_round = int(round_idx)
            now = _utc_now_iso()
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE;")
            try:
                sid = self._resolve_session_id(session_id)
                row = self._conn.execute(
                    "SELECT current_round FROM sessions WHERE session_id = ?;",
                    (sid,),
                ).fetchone()
                current_round = int(row["current_round"])
                if target_round > current_round:
                    raise ValueError(
                        f"Cannot rollback to round {target_round} beyond current_round {current_round}."
                    )
                self._conn.execute(
                    "DELETE FROM assignments WHERE session_id = ? AND round_idx > ?;",
                    (sid, target_round),
                )
                self._conn.execute(
                    "UPDATE rounds SET rolled_back = 1 WHERE session_id = ? AND round_idx > ?;",
                    (sid, target_round),
                )
                self._conn.execute(
                    "UPDATE sessions SET current_round = ?, updated_at = ? WHERE session_id = ?;",
                    (target_round, now, sid),
                )
                remaining = self._fetch_assignments_for_round(sid, target_round)
                self._conn.commit()
                return remaining
            except Exception:
                self._conn.rollback()
                raise

    def get_current_assignments(
        self,
        session_id: str | None = None,
    ) -> dict[str, LabelAssignment]:
        """Return the latest active LabelAssignment per sample_id up to current_round."""
        with self._lock:
            sid = self._resolve_session_id(session_id)
            session_row = self._conn.execute(
                "SELECT current_round FROM sessions WHERE session_id = ?;",
                (sid,),
            ).fetchone()
            current_round = int(session_row["current_round"])
            return self._fetch_assignments_for_round(sid, current_round)

    def get_round_summaries(self, session_id: str | None = None) -> list[RoundSummary]:
        """Return chronological RoundSummary entries for the session."""
        with self._lock:
            sid = self._resolve_session_id(session_id)
            rows = self._conn.execute(
                """
                SELECT round_idx, accepted_count, unknown_count, review_count,
                       audit_error_rate, rolled_back, tau_sim_used, coverage
                FROM rounds
                WHERE session_id = ?
                ORDER BY round_idx ASC, id ASC;
                """,
                (sid,),
            ).fetchall()
            return [
                RoundSummary(
                    round_idx=int(r["round_idx"]),
                    accepted_count=int(r["accepted_count"]),
                    unknown_count=int(r["unknown_count"]),
                    review_count=int(r["review_count"]),
                    audit_error_rate=float(r["audit_error_rate"]),
                    rolled_back=bool(r["rolled_back"]),
                    tau_sim_used=float(r["tau_sim_used"]),
                    coverage=float(r["coverage"]),
                )
                for r in rows
            ]

    def export_history(self, session_id: str | None = None) -> dict[str, Any]:
        """Export session metadata, all round logs, and current assignments."""
        with self._lock:
            sid = self._resolve_session_id(session_id)
            sess = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?;",
                (sid,),
            ).fetchone()
            rounds = [r.to_dict() for r in self.get_round_summaries(session_id=sid)]
            assignments = {
                sample_id: item.to_dict()
                for sample_id, item in self.get_current_assignments(session_id=sid).items()
            }
            return {
                "session": {
                    "session_id": sess["session_id"],
                    "task_type": sess["task_type"],
                    "label_mode": sess["label_mode"],
                    "config": json.loads(sess["config_json"]),
                    "current_round": int(sess["current_round"]),
                    "created_at": sess["created_at"],
                    "updated_at": sess["updated_at"],
                },
                "rounds": rounds,
                "current_assignments": assignments,
            }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SessionStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
