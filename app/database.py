import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Optional

from app.config import settings
from app.models import AnalysisListItem, AnalysisResult, CompareListItem, CompareResult

AUTO_EXPIRE_HOURS = 24


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_db():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                overall_score INTEGER NOT NULL,
                summary TEXT NOT NULL,
                data TEXT NOT NULL,
                created_at REAL NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS comparisons (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                resume_summary TEXT NOT NULL,
                job_count INTEGER NOT NULL,
                top_score INTEGER NOT NULL,
                data TEXT NOT NULL,
                created_at REAL NOT NULL DEFAULT 0
            )
            """
        )


def _purge_expired() -> None:
    cutoff = time.time() - (AUTO_EXPIRE_HOURS * 3600)
    with get_db() as conn:
        conn.execute("DELETE FROM analyses WHERE created_at > 0 AND created_at < ?", (cutoff,))
        conn.execute("DELETE FROM comparisons WHERE created_at > 0 AND created_at < ?", (cutoff,))


def _strip_pii(result: AnalysisResult) -> str:
    """Store analysis results WITHOUT raw resume text or full quotes.
    Evidence fields are kept short (max 100 chars) and rewrite original_lines are removed."""
    data = result.model_dump()
    for req in data.get("requirements", []):
        if req.get("evidence"):
            req["evidence"] = req["evidence"][:100]
    for rw in data.get("rewrite_suggestions", []):
        rw["original_line"] = None
    return json.dumps(data)


def save_analysis(result: AnalysisResult) -> None:
    _purge_expired()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO analyses (id, timestamp, overall_score, summary, data, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                result.id,
                result.timestamp,
                result.overall_score,
                result.summary,
                _strip_pii(result),
                time.time(),
            ),
        )


def get_analysis(analysis_id: str) -> Optional[AnalysisResult]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT data FROM analyses WHERE id = ?", (analysis_id,)
        ).fetchone()
    if row is None:
        return None
    return AnalysisResult.model_validate_json(row["data"])


def list_analyses() -> list[AnalysisListItem]:
    _purge_expired()
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, overall_score, summary FROM analyses ORDER BY timestamp DESC"
        ).fetchall()
    return [
        AnalysisListItem(
            id=row["id"],
            timestamp=row["timestamp"],
            overall_score=row["overall_score"],
            summary=row["summary"],
        )
        for row in rows
    ]


def delete_analysis(analysis_id: str) -> bool:
    with get_db() as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    return cursor.rowcount > 0


def save_comparison(result: CompareResult) -> None:
    _purge_expired()
    job_count = len(result.jobs)
    top_score = max((j.overall_score for j in result.jobs), default=0)
    with get_db() as conn:
        conn.execute(
            "INSERT INTO comparisons (id, timestamp, resume_summary, job_count, top_score, data, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                result.id,
                result.timestamp,
                result.resume_summary,
                job_count,
                top_score,
                result.model_dump_json(),
                time.time(),
            ),
        )


def get_comparison(comparison_id: str) -> Optional[CompareResult]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT data FROM comparisons WHERE id = ?", (comparison_id,)
        ).fetchone()
    if row is None:
        return None
    return CompareResult.model_validate_json(row["data"])


def list_comparisons() -> list[CompareListItem]:
    _purge_expired()
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, resume_summary, job_count, top_score FROM comparisons ORDER BY timestamp DESC"
        ).fetchall()
    return [
        CompareListItem(
            id=row["id"],
            timestamp=row["timestamp"],
            resume_summary=row["resume_summary"],
            job_count=row["job_count"],
            top_score=row["top_score"],
        )
        for row in rows
    ]
