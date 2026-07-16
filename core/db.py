"""
core/db.py — PostgreSQL connection helpers.
"""

import psycopg2
from core.config import DB_CONFIG, JOIN_FLAGS, SCAN_FLAGS, log


def get_conn(schema: str, timeout_ms: int = 15000):
    conn = psycopg2.connect(**DB_CONFIG[schema])
    cur  = conn.cursor()
    cur.execute("SET jit = off;")
    cur.execute("SET max_parallel_workers_per_gather = 0;")
    if timeout_ms > 0:
        cur.execute(f"SET statement_timeout = {int(timeout_ms)};")
    conn.commit()
    return conn, cur


def set_flags(cur, join_method: str, scan_type: str):
    flags = {}
    if join_method in JOIN_FLAGS: flags.update(JOIN_FLAGS[join_method])
    if scan_type   in SCAN_FLAGS: flags.update(SCAN_FLAGS[scan_type])
    for k, v in flags.items():
        cur.execute(f"SET {k} = {v};")


def reset_flags(cur):
    for flag in ["enable_hashjoin", "enable_mergejoin", "enable_nestloop",
                 "enable_seqscan",  "enable_indexscan",  "enable_bitmapscan"]:
        cur.execute(f"SET {flag} = on;")
