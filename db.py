#!/usr/bin/env python3
"""SQLite persistence layer for WinGo 1M Adaptive Analyzer (WAL mode, zero deps)."""

import csv
import datetime
import json
import os
import sqlite3
import threading

DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DIR, "wingo.db")
LEGACY_STATE_PATH = os.path.join(DIR, "state.json")

_INIT_LOCK = threading.Lock()
_INITIALIZED = False


def _connect():
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db():
    global _INITIALIZED
    if _INITIALIZED:
        return
    with _INIT_LOCK:
        if _INITIALIZED:
            return
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS draws (
                    issue TEXT PRIMARY KEY,
                    number INTEGER NOT NULL,
                    bs TEXT NOT NULL,
                    col TEXT NOT NULL,
                    ec TEXT NOT NULL,
                    raw_color TEXT NOT NULL DEFAULT '',
                    first_seen_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending (
                    issue TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settled (
                    issue TEXT PRIMARY KEY,
                    pred_bs TEXT NOT NULL,
                    actual_bs TEXT NOT NULL,
                    bs_hit INTEGER NOT NULL,
                    pred_col TEXT NOT NULL,
                    actual_col TEXT NOT NULL,
                    col_hit INTEGER NOT NULL,
                    pred_nums_json TEXT NOT NULL,
                    actual_num INTEGER NOT NULL,
                    num_hit INTEGER NOT NULL,
                    bs_votes_json TEXT NOT NULL DEFAULT '{}',
                    col_votes_json TEXT NOT NULL DEFAULT '{}',
                    models_json TEXT NOT NULL DEFAULT '{}',
                    settled_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS model_results (
                    issue TEXT NOT NULL,
                    model TEXT NOT NULL,
                    pred_bs TEXT NOT NULL,
                    actual_bs TEXT NOT NULL,
                    bs_hit INTEGER NOT NULL,
                    bs_conf REAL,
                    pred_col TEXT NOT NULL,
                    actual_col TEXT NOT NULL,
                    col_hit INTEGER NOT NULL,
                    col_conf REAL,
                    pred_nums_json TEXT NOT NULL,
                    actual_num INTEGER NOT NULL,
                    num_hit INTEGER NOT NULL,
                    settled_at TEXT NOT NULL,
                    PRIMARY KEY (issue, model)
                );
                CREATE TABLE IF NOT EXISTS strategy_results (
                    issue TEXT NOT NULL,
                    model TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    target TEXT NOT NULL,
                    vote TEXT,
                    prob REAL,
                    actual TEXT NOT NULL,
                    hit INTEGER,
                    settled_at TEXT NOT NULL,
                    PRIMARY KEY (issue, model, strategy, target)
                );
                CREATE TABLE IF NOT EXISTS settled_archive (
                    archived_at TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    pred_bs TEXT NOT NULL,
                    actual_bs TEXT NOT NULL,
                    bs_hit INTEGER NOT NULL,
                    pred_col TEXT NOT NULL,
                    actual_col TEXT NOT NULL,
                    col_hit INTEGER NOT NULL,
                    pred_nums_json TEXT NOT NULL,
                    actual_num INTEGER NOT NULL,
                    num_hit INTEGER NOT NULL,
                    bs_votes_json TEXT NOT NULL DEFAULT '{}',
                    col_votes_json TEXT NOT NULL DEFAULT '{}',
                    models_json TEXT NOT NULL DEFAULT '{}',
                    settled_at TEXT NOT NULL,
                    PRIMARY KEY (archived_at, issue)
                );
                CREATE TABLE IF NOT EXISTS model_results_archive (
                    archived_at TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    model TEXT NOT NULL,
                    pred_bs TEXT NOT NULL,
                    actual_bs TEXT NOT NULL,
                    bs_hit INTEGER NOT NULL,
                    bs_conf REAL,
                    pred_col TEXT NOT NULL,
                    actual_col TEXT NOT NULL,
                    col_hit INTEGER NOT NULL,
                    col_conf REAL,
                    pred_nums_json TEXT NOT NULL,
                    actual_num INTEGER NOT NULL,
                    num_hit INTEGER NOT NULL,
                    settled_at TEXT NOT NULL,
                    PRIMARY KEY (archived_at, issue, model)
                );
                CREATE TABLE IF NOT EXISTS strategy_results_archive (
                    archived_at TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    model TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    target TEXT NOT NULL,
                    vote TEXT,
                    prob REAL,
                    actual TEXT NOT NULL,
                    hit INTEGER,
                    settled_at TEXT NOT NULL,
                    PRIMARY KEY (archived_at, issue, model, strategy, target)
                );
                """
            )
            conn.commit()
            _migrate_legacy_json(conn)
            _backfill_normalized_tables(conn)
        finally:
            conn.close()
        _INITIALIZED = True


def _write_normalized_row(conn, rec, settled_at):
    iss = str(rec["issue"])
    actual_bs = rec["actual_bs"]
    actual_col = rec["actual_col"]
    actual_num = int(rec["actual_num"])
    models = rec.get("models") or {}

    # Fallback for older adaptive-only rows
    if not models:
        models = {
            "adaptive": {
                "pred_bs": rec["pred_bs"],
                "pred_col": rec["pred_col"],
                "pred_nums": rec.get("pred_nums") or [],
                "bs_conf": rec.get("bs_conf"),
                "col_conf": rec.get("col_conf"),
                "bs_hit": rec["bs_hit"],
                "col_hit": rec["col_hit"],
                "num_hit": rec["num_hit"],
                "bs_votes": rec.get("bs_votes") or {},
                "col_votes": rec.get("col_votes") or {},
            }
        }

    for mk, mp in models.items():
        if not mp:
            continue
        conn.execute(
            """
            INSERT OR IGNORE INTO model_results (
                issue, model, pred_bs, actual_bs, bs_hit, bs_conf,
                pred_col, actual_col, col_hit, col_conf,
                pred_nums_json, actual_num, num_hit, settled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                iss, mk, mp["pred_bs"], actual_bs, int(mp["bs_hit"]), mp.get("bs_conf"),
                mp["pred_col"], actual_col, int(mp["col_hit"]), mp.get("col_conf"),
                json.dumps(mp.get("pred_nums") or []), actual_num, int(mp["num_hit"]), settled_at,
            ),
        )
        for target, actual_val, v_key, p_key in (
            ("bs", actual_bs, "bs_votes", "bs_probs"),
            ("col", actual_col, "col_votes", "col_probs"),
        ):
            votes = mp.get(v_key) or {}
            probs = mp.get(p_key) or {}
            names = set(votes.keys()) | set(probs.keys())
            for sname in names:
                v = votes.get(sname)
                p = probs.get(sname)
                hit = None if v is None else int(v == actual_val)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO strategy_results (
                        issue, model, strategy, target, vote, prob, actual, hit, settled_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (iss, mk, sname, target, v, p, actual_val, hit, settled_at),
                )


def _backfill_normalized_tables(conn):
    """Ensure all existing `settled` rows are mirrored in `model_results` and `strategy_results`."""
    rows = conn.execute("SELECT * FROM settled ORDER BY issue ASC").fetchall()
    if not rows:
        return
    for r in rows:
        rec = {
            "issue": r["issue"],
            "pred_bs": r["pred_bs"],
            "actual_bs": r["actual_bs"],
            "bs_hit": int(r["bs_hit"]),
            "pred_col": r["pred_col"],
            "actual_col": r["actual_col"],
            "col_hit": int(r["col_hit"]),
            "pred_nums": json.loads(r["pred_nums_json"]),
            "actual_num": int(r["actual_num"]),
            "num_hit": int(r["num_hit"]),
            "bs_votes": json.loads(r["bs_votes_json"]),
            "col_votes": json.loads(r["col_votes_json"]),
            "models": json.loads(r["models_json"]),
        }
        _write_normalized_row(conn, rec, r["settled_at"])
    conn.commit()


def _migrate_legacy_json(conn):
    """One-time import from state.json if SQLite settled & pending are empty."""
    cur_s = conn.execute("SELECT COUNT(*) FROM settled").fetchone()[0]
    cur_p = conn.execute("SELECT COUNT(*) FROM pending").fetchone()[0]
    if cur_s > 0 or cur_p > 0:
        return
    if not os.path.exists(LEGACY_STATE_PATH):
        return
    try:
        with open(LEGACY_STATE_PATH) as f:
            state = json.load(f)
    except Exception:
        return

    for iss, pred in (state.get("pending") or {}).items():
        conn.execute(
            "INSERT OR IGNORE INTO pending (issue, payload_json, created_at) VALUES (?, ?, ?)",
            (str(iss), json.dumps(pred), pred.get("created_at") or ""),
        )

    for rec in state.get("settled") or []:
        conn.execute(
            """
            INSERT OR IGNORE INTO settled (
                issue, pred_bs, actual_bs, bs_hit,
                pred_col, actual_col, col_hit,
                pred_nums_json, actual_num, num_hit,
                bs_votes_json, col_votes_json, models_json, settled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(rec["issue"]),
                rec["pred_bs"],
                rec["actual_bs"],
                int(rec["bs_hit"]),
                rec["pred_col"],
                rec["actual_col"],
                int(rec["col_hit"]),
                json.dumps(rec.get("pred_nums") or []),
                int(rec["actual_num"]),
                int(rec["num_hit"]),
                json.dumps(rec.get("bs_votes") or {}),
                json.dumps(rec.get("col_votes") or {}),
                json.dumps(rec.get("models") or {}),
                rec.get("settled_at") or "",
            ),
        )
    conn.commit()


def save_draws(draws, seen_at):
    init_db()
    conn = _connect()
    try:
        conn.executemany(
            """
            INSERT OR IGNORE INTO draws (issue, number, bs, col, ec, raw_color, first_seen_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (d["issue"], int(d["n"]), d["bs"], d["col"], d["ec"], d.get("raw_color", ""), seen_at)
                for d in draws
            ],
        )
        conn.commit()
    finally:
        conn.close()


def count_draws():
    init_db()
    conn = _connect()
    try:
        return int(conn.execute("SELECT COUNT(*) FROM draws").fetchone()[0])
    finally:
        conn.close()


def count_settled():
    init_db()
    conn = _connect()
    try:
        return int(conn.execute("SELECT COUNT(*) FROM settled").fetchone()[0])
    finally:
        conn.close()


def count_archived():
    init_db()
    conn = _connect()
    try:
        return int(conn.execute("SELECT COUNT(*) FROM settled_archive").fetchone()[0])
    finally:
        conn.close()


def get_all_draws():
    """Return every archived draw ordered chronologically (oldest -> newest)."""
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT issue, number, bs, col, ec, raw_color FROM draws ORDER BY issue ASC"
        ).fetchall()
        return [
            {
                "issue": r["issue"],
                "n": int(r["number"]),
                "bs": r["bs"],
                "col": r["col"],
                "ec": r["ec"],
                "raw_color": r["raw_color"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def export_draws_csv(path):
    """Atomically export every draw in SQLite to CSV (oldest -> newest)."""
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT issue, number, bs, col, ec, raw_color, first_seen_at "
            "FROM draws ORDER BY issue ASC"
        ).fetchall()
    finally:
        conn.close()
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["issue", "number", "bs", "col", "ec", "raw_color", "first_seen_at"])
        for r in rows:
            w.writerow([
                r["issue"], r["number"], r["bs"], r["col"],
                r["ec"], r["raw_color"], r["first_seen_at"],
            ])
    os.replace(tmp, path)
    return len(rows)


def export_history_csv(path):
    """Atomically export every settled model prediction in SQLite to CSV."""
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT issue, model, pred_bs, actual_bs, bs_hit, "
            "pred_col, actual_col, col_hit, pred_nums_json, actual_num, num_hit "
            "FROM model_results ORDER BY issue ASC, model ASC"
        ).fetchall()
    finally:
        conn.close()
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "issue", "model", "pred_bs", "actual_bs", "bs_hit",
            "pred_col", "actual_col", "col_hit",
            "pred_nums", "actual_num", "num_hit",
        ])
        for r in rows:
            nums = json.loads(r["pred_nums_json"])
            w.writerow([
                r["issue"], r["model"], r["pred_bs"], r["actual_bs"], r["bs_hit"],
                r["pred_col"], r["actual_col"], r["col_hit"],
                "-".join(map(str, nums)), r["actual_num"], r["num_hit"],
            ])
    os.replace(tmp, path)
    return len(rows)


def get_recent_draws(limit=100):
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT issue, number, bs, col, ec, raw_color FROM draws ORDER BY issue DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out = [
            {
                "issue": r["issue"],
                "n": int(r["number"]),
                "bs": r["bs"],
                "col": r["col"],
                "ec": r["ec"],
                "raw_color": r["raw_color"],
            }
            for r in reversed(rows)
        ]
        return out
    finally:
        conn.close()


def load_pending():
    init_db()
    conn = _connect()
    try:
        rows = conn.execute("SELECT issue, payload_json FROM pending").fetchall()
        return {r["issue"]: json.loads(r["payload_json"]) for r in rows}
    finally:
        conn.close()


def save_pending_if_absent(issue, payload):
    init_db()
    conn = _connect()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO pending (issue, payload_json, created_at) VALUES (?, ?, ?)",
            (str(issue), json.dumps(payload), payload.get("created_at") or ""),
        )
        conn.commit()
    finally:
        conn.close()


def delete_pending(issue):
    init_db()
    conn = _connect()
    try:
        conn.execute("DELETE FROM pending WHERE issue = ?", (str(issue),))
        conn.commit()
    finally:
        conn.close()


def insert_settled(rec, settled_at):
    init_db()
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO settled (
                issue, pred_bs, actual_bs, bs_hit,
                pred_col, actual_col, col_hit,
                pred_nums_json, actual_num, num_hit,
                bs_votes_json, col_votes_json, models_json, settled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(rec["issue"]),
                rec["pred_bs"],
                rec["actual_bs"],
                int(rec["bs_hit"]),
                rec["pred_col"],
                rec["actual_col"],
                int(rec["col_hit"]),
                json.dumps(rec.get("pred_nums") or []),
                int(rec["actual_num"]),
                int(rec["num_hit"]),
                json.dumps(rec.get("bs_votes") or {}),
                json.dumps(rec.get("col_votes") or {}),
                json.dumps(rec.get("models") or {}),
                settled_at,
            ),
        )
        _write_normalized_row(conn, rec, settled_at)
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def load_all_settled():
    """Return all settled records ordered chronologically (oldest -> newest)."""
    init_db()
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM settled ORDER BY issue ASC").fetchall()
        out = []
        for r in rows:
            out.append({
                "issue": r["issue"],
                "pred_bs": r["pred_bs"],
                "actual_bs": r["actual_bs"],
                "bs_hit": int(r["bs_hit"]),
                "pred_col": r["pred_col"],
                "actual_col": r["actual_col"],
                "col_hit": int(r["col_hit"]),
                "pred_nums": json.loads(r["pred_nums_json"]),
                "actual_num": int(r["actual_num"]),
                "num_hit": int(r["num_hit"]),
                "bs_votes": json.loads(r["bs_votes_json"]),
                "col_votes": json.loads(r["col_votes_json"]),
                "models": json.loads(r["models_json"]),
                "settled_at": r["settled_at"],
            })
        return out
    finally:
        conn.close()


def reset_predictions(archived_at=None):
    """Archive active predictions before clearing them; archived draws stay intact."""
    init_db()
    ts = archived_at or datetime.datetime.now(datetime.timezone.utc).isoformat()
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO settled_archive (
                archived_at, issue, pred_bs, actual_bs, bs_hit,
                pred_col, actual_col, col_hit,
                pred_nums_json, actual_num, num_hit,
                bs_votes_json, col_votes_json, models_json, settled_at
            )
            SELECT ?, issue, pred_bs, actual_bs, bs_hit,
                   pred_col, actual_col, col_hit,
                   pred_nums_json, actual_num, num_hit,
                   bs_votes_json, col_votes_json, models_json, settled_at
            FROM settled
            """,
            (ts,),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO model_results_archive (
                archived_at, issue, model, pred_bs, actual_bs, bs_hit, bs_conf,
                pred_col, actual_col, col_hit, col_conf,
                pred_nums_json, actual_num, num_hit, settled_at
            )
            SELECT ?, issue, model, pred_bs, actual_bs, bs_hit, bs_conf,
                   pred_col, actual_col, col_hit, col_conf,
                   pred_nums_json, actual_num, num_hit, settled_at
            FROM model_results
            """,
            (ts,),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO strategy_results_archive (
                archived_at, issue, model, strategy, target,
                vote, prob, actual, hit, settled_at
            )
            SELECT ?, issue, model, strategy, target,
                   vote, prob, actual, hit, settled_at
            FROM strategy_results
            """,
            (ts,),
        )
        conn.execute("DELETE FROM pending")
        conn.execute("DELETE FROM settled")
        conn.execute("DELETE FROM model_results")
        conn.execute("DELETE FROM strategy_results")
        conn.commit()
        return ts
    finally:
        conn.close()
