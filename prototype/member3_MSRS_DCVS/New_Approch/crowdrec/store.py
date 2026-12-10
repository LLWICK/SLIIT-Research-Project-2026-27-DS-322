"""National planted area entered by an agriculture expert. Starts at zero."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from . import config


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(Path(os.getenv("CROWDREC_DB", config.DB_PATH)))
    connection.execute(
        """CREATE TABLE IF NOT EXISTS planted_area (
            crop TEXT, season TEXT, year INTEGER, hectares REAL NOT NULL CHECK(hectares >= 0),
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (crop, season, year))"""
    )
    return connection


def planted(season: str, year: int) -> dict[str, float]:
    with closing(_connect()) as connection:
        rows = connection.execute("SELECT crop, hectares FROM planted_area WHERE season = ? AND year = ?", (season, year))
        saved = dict(rows.fetchall())
    return {crop: saved.get(crop, 0.0) for crop in config.CROPS}


def set_planted(crop: str, season: str, year: int, hectares: float) -> None:
    if crop not in config.CROPS:
        raise ValueError(f"unknown crop: {crop}")
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO planted_area (crop, season, year, hectares) VALUES (?, ?, ?, ?)",
            (crop, season, year, hectares),
        )
