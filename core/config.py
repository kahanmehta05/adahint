"""
core/config.py — All environment variables, constants, and paths.
"""

import os
import re
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("qrt")

# ── General server config ─────────────────────────────────────────────────────
HOST            = os.getenv("HOST", "0.0.0.0")
PORT            = int(os.getenv("PORT", "5001"))
FLASK_DEBUG     = os.getenv("FLASK_DEBUG", "false").lower() == "true"
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")
MAX_SQL_LENGTH  = int(os.getenv("MAX_SQL_LENGTH", "50000"))
RATE_LIMIT_RPM  = int(os.getenv("RATE_LIMIT_RPM", "60"))

# ── Auto-retrain ──────────────────────────────────────────────────────────────
AUTO_RETRAIN_EVERY: int    = int(os.getenv("AUTO_RETRAIN_EVERY", "3"))
HIGH_QERROR_THRESHOLD: float = float(os.getenv("HIGH_QERROR_THRESHOLD", "2.0"))

# ── Model paths — point prediction (XGBoost, phase1 baseline) ─────────────────
TPCH_XGB_PATH = os.getenv("TPCH_XGB_PATH", "results/phase1_baseline/tpch/20260214_130610/models/xgboost.pkl")
IMDB_XGB_PATH = os.getenv("IMDB_XGB_PATH", "results/phase1_baseline/imdb/20260214_130620/models/xgboost.pkl")


# ── DB config ─────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "tpch": {
        "dbname":   os.getenv("TPCH_DB_NAME", "mytpch"),
        "user":     os.getenv("TPCH_DB_USER", "postgres"),
        "password": os.getenv("TPCH_DB_PASS", "postgres"),
        "host":     os.getenv("TPCH_DB_HOST", "localhost"),
        "port":     int(os.getenv("TPCH_DB_PORT", "5432")),
    },
    "imdb": {
        "dbname":   os.getenv("IMDB_DB_NAME", "imdb"),
        "user":     os.getenv("IMDB_DB_USER", "postgres"),
        "password": os.getenv("IMDB_DB_PASS", "postgres"),
        "host":     os.getenv("IMDB_DB_HOST", "localhost"),
        "port":     int(os.getenv("IMDB_DB_PORT", "5432")),
    },
}

# Maximum parallel DB connections for enumerate_plans
ENUM_MAX_WORKERS = int(os.getenv("ENUM_MAX_WORKERS", "9"))
# Join-order exploration limits
MAX_JOIN_ORDERS = 3          # absolute cap on join-order variants generated
MAX_ENUM_PLANS  = 15         # hard cap on total non-pg_natural plans evaluated

# ── Features & constants ──────────────────────────────────────────────────────
FEATURE_ORDER = [
    "plan_total_cost", "plan_startup_cost", "plan_rows", "plan_width",
    "num_plan_nodes", "plan_depth", "max_plan_rows",
    "num_seq_scan", "num_index_scan", "num_bitmap_scan",
    "num_hash_join", "num_merge_join", "num_nested_loop",
    "num_aggregate", "num_sort", "num_limit", "num_materialize",
    "num_gather", "num_joins", "num_relations", "num_predicates",
]

FEATURE_IMPACT = {
    "plan_total_cost": +1, "plan_startup_cost": +1, "plan_rows": +1, "plan_width": +1,
    "num_plan_nodes": +1,  "plan_depth": +1,        "max_plan_rows": +1,
    "num_seq_scan": +1,    "num_index_scan": -1,    "num_bitmap_scan": -1,
    "num_hash_join": -1,   "num_merge_join": 0,     "num_nested_loop": +1,
    "num_aggregate": +1,   "num_sort": +1,           "num_limit": -1,
    "num_materialize": +1, "num_gather": 0,          "num_joins": +1,
    "num_relations": +1,   "num_predicates": +1,
}

IMDB_TABLES = {
    "title", "cast_info", "name", "movie_info", "info_type", "kind_type",
    "role_type", "keyword", "movie_keyword", "movie_companies", "company_name",
    "person_info", "aka_name", "aka_title", "complete_cast", "comp_cast_type",
    "movie_link", "link_type", "char_name",
}
TPCH_TABLES = {"orders", "lineitem", "customer", "supplier", "part", "partsupp", "nation", "region"}

JOIN_FLAGS = {
    "Hash Join":   {"enable_hashjoin": "on",  "enable_mergejoin": "off", "enable_nestloop": "off"},
    "Merge Join":  {"enable_hashjoin": "off", "enable_mergejoin": "on",  "enable_nestloop": "off"},
    "Nested Loop": {"enable_hashjoin": "off", "enable_mergejoin": "off", "enable_nestloop": "on"},
}
SCAN_FLAGS = {
    "Sequential Scan":  {"enable_seqscan": "on",  "enable_indexscan": "off", "enable_bitmapscan": "off"},
    "Index Scan":       {"enable_seqscan": "off", "enable_indexscan": "on",  "enable_bitmapscan": "off"},
    "Bitmap Heap Scan": {"enable_seqscan": "off", "enable_indexscan": "off", "enable_bitmapscan": "on"},
}

# ── SQL validation ────────────────────────────────────────────────────────────
_MAX_SQL_LEN    = int(os.getenv("MAX_SQL_LENGTH", "50000"))
_ALLOWED_SQL_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_DISALLOWED_RE  = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|EXEC|EXECUTE|COPY|GRANT|REVOKE)\b",
    re.IGNORECASE,
)

# ── Feedback / telemetry paths ────────────────────────────────────────────────
FEEDBACK_DIR = Path("feedback")
FEEDBACK_DIR.mkdir(exist_ok=True)
FEEDBACK_CSV   = FEEDBACK_DIR / "feedback.csv"
TELEMETRY_FILE = FEEDBACK_DIR / "execution_telemetry.jsonl"
_FEEDBACK_COLS = (
    ["timestamp", "schema", "join_method", "scan_type", "actual_ms", "log_actual", "sql"]
    + FEATURE_ORDER
)
FEEDBACK_WATERMARK      = FEEDBACK_DIR / "watermark.json"
HIGH_QERROR_BUFFER_FILE = FEEDBACK_DIR / "high_qerror_buffer.json"
