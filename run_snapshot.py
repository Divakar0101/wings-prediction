#!/usr/bin/env python3
"""Run one analysis pass, flush SQLite WAL, and export static JSON for GitHub Pages."""

import json
import os
import sqlite3
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)

import analyze  # noqa: E402
import db  # noqa: E402

DOCS_DIR = os.path.join(DIR, "docs")
OUT_JSON = os.path.join(DOCS_DIR, "data.json")


def checkpoint_sqlite():
    if not os.path.exists(db.DB_PATH):
        return
    conn = sqlite3.connect(db.DB_PATH, timeout=10.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.commit()
    finally:
        conn.close()


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    result = analyze.run_analysis(save_pending=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, separators=(",", ":"))
    checkpoint_sqlite()
    print(
        f"[snapshot] open={result['open_issue']} "
        f"db_draws={result['db_draws']} "
        f"settled={result['stats']['total']} "
        f"adaptive={result['models']['adaptive']['bs']}/{result['models']['adaptive']['col']}"
    )


if __name__ == "__main__":
    main()
