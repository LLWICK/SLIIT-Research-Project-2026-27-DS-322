"""Expert planting reports and farmer commitments (SQLite). Both start empty."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from . import config


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(Path(os.getenv("CROWDREC_DB", config.DB_PATH)))
    connection.row_factory = sqlite3.Row
    connection.executescript(
        """CREATE TABLE IF NOT EXISTS expert_report (
            crop TEXT, season TEXT, year INTEGER, hectares REAL NOT NULL CHECK(hectares >= 0),
            as_of TEXT NOT NULL, PRIMARY KEY (crop, season, year));
        CREATE TABLE IF NOT EXISTS commitment (
            id INTEGER PRIMARY KEY AUTOINCREMENT, farmer TEXT NOT NULL, district TEXT NOT NULL,
            crop TEXT NOT NULL, season TEXT NOT NULL, year INTEGER NOT NULL,
            hectares REAL NOT NULL CHECK(hectares > 0), status TEXT NOT NULL DEFAULT 'confirmed',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP);"""
    )
    return connection


def _check(crop: str) -> None:
    if crop not in config.CROPS:
        raise ValueError(f"unknown crop: {crop}")


def reports(season: str, year: int) -> dict[str, tuple[float, date | None]]:
    with closing(_connect()) as c:
        found = c.execute("SELECT crop, hectares, as_of FROM expert_report WHERE season = ? AND year = ?", (season, year)).fetchall()
    saved = {r["crop"]: (r["hectares"], date.fromisoformat(r["as_of"])) for r in found}
    return {crop: saved.get(crop, (0.0, None)) for crop in config.CROPS}


def set_report(crop: str, season: str, year: int, hectares: float, as_of: date) -> None:
    _check(crop)
    with closing(_connect()) as c, c:
        c.execute("INSERT OR REPLACE INTO expert_report VALUES (?, ?, ?, ?, ?)", (crop, season, year, hectares, as_of.isoformat()))


def committed(season: str, year: int) -> dict[str, float]:
    with closing(_connect()) as c:
        found = c.execute(
            "SELECT crop, SUM(hectares) AS ha FROM commitment WHERE season = ? AND year = ? AND status = 'confirmed' GROUP BY crop",
            (season, year),
        ).fetchall()
    return {r["crop"]: r["ha"] for r in found}


def commitments(season: str, year: int) -> list[dict]:
    with closing(_connect()) as c:
        found = c.execute(
            "SELECT * FROM commitment WHERE season = ? AND year = ? AND status = 'confirmed' ORDER BY id", (season, year)
        ).fetchall()
    return [dict(r) for r in found]


def add_commitment(farmer: str, district: str, crop: str, season: str, year: int, hectares: float) -> int:
    _check(crop)
    with closing(_connect()) as c, c:
        return c.execute(
            "INSERT INTO commitment (farmer, district, crop, season, year, hectares) VALUES (?, ?, ?, ?, ?, ?)",
            (farmer, district, crop, season, year, hectares),
        ).lastrowid


def cancel_commitment(commitment_id: int) -> bool:
    with closing(_connect()) as c, c:
        return c.execute("UPDATE commitment SET status = 'cancelled' WHERE id = ? AND status = 'confirmed'", (commitment_id,)).rowcount == 1
