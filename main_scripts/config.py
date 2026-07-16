import os

# =========================
# Global Configuration
# =========================

# ---------- Paths ----------
# This ensures "outputs" is always inside your project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_BASE_DIR = os.path.join(BASE_DIR, "outputs")

# ---------- Database ----------
DB_CONFIG = {
    "tpch": {
        "dbname": "mytpch",
        "user": "postgres",
        "password": "postgres",
        "host": "localhost",
        "port": 5432
    },
    "imdb": {
        "dbname": "imdb",
        "user": "postgres",
        "password": "postgres",
        "host": "localhost",
        "port": 5432
    }
}

# ---------- Workload ----------
NUM_QUERIES = 20000  # Set to 10 for your first "smoke test"
RANDOM_SEED = 42

# ---------- Execution ----------
NUM_RUNS_MEDIAN = 11       # Total measurement runs per query
