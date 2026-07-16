import random
import hashlib
import os
import sys
from config import NUM_QUERIES, RANDOM_SEED, OUTPUT_BASE_DIR

# -------------------------------------------------
# Arguments
# -------------------------------------------------
if len(sys.argv) != 2:
    print("Usage: python 1_generate_queries.py <tpch|imdb>")
    sys.exit(1)

schema = sys.argv[1].lower()
assert schema in ("tpch", "imdb")

random.seed(RANDOM_SEED)

# -------------------------------------------------
# Schema definitions (OLDER STYLE, EXPRESSIVE)
# -------------------------------------------------
if schema == "tpch":
    TABLES = {
        "orders": ["o_orderkey", "o_custkey", "o_totalprice"],
        "lineitem": ["l_orderkey", "l_quantity", "l_extendedprice"],
        "customer": ["c_custkey", "c_acctbal"],
        "supplier": ["s_suppkey"],
        "part": ["p_partkey", "p_retailprice"]
    }

    JOINS = [
        ("orders", "o_orderkey", "lineitem", "l_orderkey"),
        ("orders", "o_custkey", "customer", "c_custkey"),
        ("lineitem", "l_partkey", "part", "p_partkey"),
        ("lineitem", "l_suppkey", "supplier", "s_suppkey")
    ]

elif schema == "imdb":
    TABLES = {
        "title_basics": ["tconst", "startyear", "runtimeminutes"],
        "title_principals": ["tconst", "nconst", "category"],
        "name_basics": ["nconst", "birthyear"],
        "title_ratings": ["tconst", "averagerating", "numvotes"]
    }

    JOINS = [
        ("title_basics", "tconst", "title_principals", "tconst"),
        ("title_principals", "nconst", "name_basics", "nconst"),
        ("title_basics", "tconst", "title_ratings", "tconst")
    ]

# -------------------------------------------------
# Predicate value realism
# -------------------------------------------------
def realistic_value(col):
    col = col.lower()
    if "price" in col or "rating" in col:
        return random.randint(10, 10000)
    if "quantity" in col or "minutes" in col:
        return random.randint(1, 300)
    if "year" in col:
        return random.randint(1950, 2020)
    return random.randint(1, 100000)

# -------------------------------------------------
# Query Generator (WorkGen-style)
# -------------------------------------------------
def generate_query():
    used_tables = set()
    joins = []

    base = random.choice(list(TABLES.keys()))
    used_tables.add(base)

    # ---- Bidirectional join expansion ----
    K_JOIN = random.randint(1, 3)

    while len(joins) < K_JOIN:
        candidates = [
            j for j in JOINS
            if (j[0] in used_tables and j[2] not in used_tables) or
               (j[2] in used_tables and j[0] not in used_tables)
        ]
        if not candidates:
            break

        j = random.choice(candidates)
        if j[0] in used_tables:
            joins.append(j)
            used_tables.add(j[2])
        else:
            joins.append((j[2], j[3], j[0], j[1]))
            used_tables.add(j[0])

    # ---- Projection & Aggregation ----
    select_exprs = []
    group_by_cols = []
    num_aggs = 0
    P_AGG = 0.3

    for t in used_tables:
        col = random.choice(TABLES[t])
        if random.random() < P_AGG:
            agg = random.choice(["SUM", "AVG", "MAX"])
            select_exprs.append(f"{agg}({t}.{col})")
            num_aggs += 1
        else:
            select_exprs.append(f"{t}.{col}")
            group_by_cols.append(f"{t}.{col}")

    query = f"SELECT {', '.join(select_exprs)} FROM {base}"

    for (t1, c1, t2, c2) in joins:
        query += f" JOIN {t2} ON {t1}.{c1} = {t2}.{c2}"

    # ---- Predicates ----
    if random.random() < 0.5:
        pred_table = random.choice(list(used_tables))
        pred_col = random.choice(TABLES[pred_table])
        query += f" WHERE {pred_table}.{pred_col} > {realistic_value(pred_col)}"

    # ---- GROUP BY ----
    if num_aggs > 0 and group_by_cols:
        query += " GROUP BY " + ", ".join(group_by_cols)

    # ---- ORDER BY & LIMIT ----
    if random.random() < 0.5:
        query += " ORDER BY 1 DESC"

    query += f" LIMIT {random.randint(10, 100)};"
    return query

# -------------------------------------------------
# Main
# -------------------------------------------------
out_dir = os.path.join(OUTPUT_BASE_DIR, schema)
os.makedirs(out_dir, exist_ok=True)

seen = set()
out_file = os.path.join(out_dir, "queries.sql")

with open(out_file, "w") as f:
    while len(seen) < NUM_QUERIES:
        q = generate_query()
        h = hashlib.md5(q.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            f.write(q + "\n")

print(f"✅ Generated {NUM_QUERIES} expressive {schema.upper()} queries → {out_file}")
