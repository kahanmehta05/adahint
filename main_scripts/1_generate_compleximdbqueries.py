import random
import hashlib
import os
import sys

# -------------------------------------------------
# Config (UNCHANGED)
# -------------------------------------------------
try:
    from config import NUM_QUERIES, RANDOM_SEED, OUTPUT_BASE_DIR
except ImportError:
    NUM_QUERIES = 5000
    RANDOM_SEED = 999
    OUTPUT_BASE_DIR = "./results"

random.seed(RANDOM_SEED)

out_dir = os.path.join(OUTPUT_BASE_DIR, "imdb")
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, "queries_set2.sql")

print(f"🚀 Generating {NUM_QUERIES} Research-Grade IMDb queries...")
print(f"📂 Output file: {out_file}")

# -------------------------------------------------
# Semantic Schema (IMDb-aware)
# -------------------------------------------------

SEMANTIC_CHAINS = [
    ["title", "kind_type"],
    ["title", "movie_info", "info_type"],
    ["title", "cast_info", "role_type"],
    ["title", "cast_info", "name"],
    ["title", "movie_companies", "company_name"],
    ["title", "movie_keyword", "keyword"],
]

JOIN_CONDITIONS = {
    ("title", "kind_type"): "title.kind_id = kind_type.id",
    ("title", "movie_info"): "title.id = movie_info.movie_id",
    ("movie_info", "info_type"): "movie_info.info_type_id = info_type.id",
    ("title", "cast_info"): "title.id = cast_info.movie_id",
    ("cast_info", "role_type"): "cast_info.role_id = role_type.id",
    ("cast_info", "name"): "cast_info.person_id = name.id",
    ("title", "movie_companies"): "title.id = movie_companies.movie_id",
    ("movie_companies", "company_name"): "movie_companies.company_id = company_name.id",
    ("title", "movie_keyword"): "title.id = movie_keyword.movie_id",
    ("movie_keyword", "keyword"): "movie_keyword.keyword_id = keyword.id",
}

# -------------------------------------------------
# Anchors & Filters
# -------------------------------------------------

ANCHORS = {
    "title": [
        "title.production_year BETWEEN 1980 AND 2018"
    ],
    "kind_type": [
        "kind_type.kind IN ('movie', 'tv series')"
    ],
    "info_type": [
        "info_type.info IN ('genres', 'rating', 'votes')"
    ],
}

SOFT_FILTERS = {
    "role_type": [
        "role_type.role IN ('actor', 'actress', 'director')"
    ],
    "company_name": [
        "company_name.country_code IN ('[us]', '[gb]', '[in]')"
    ],
}

# -------------------------------------------------
# Query Generator
# -------------------------------------------------

def generate_query():
    joined_tables = {"title"}
    join_clauses = []

    # 1️⃣ Choose semantic chains
    chains = random.sample(SEMANTIC_CHAINS, random.randint(2, 3))

    for chain in chains:
        for i in range(len(chain) - 1):
            t1, t2 = chain[i], chain[i + 1]
            if t1 in joined_tables and t2 not in joined_tables:
                join_clauses.append(
                    f"JOIN {t2} ON {JOIN_CONDITIONS[(t1, t2)]}"
                )
                joined_tables.add(t2)

    # 2️⃣ WHERE clauses (anchor-aware)
    where_clauses = []

    available_anchors = [t for t in ANCHORS if t in joined_tables]
    if not available_anchors:
        return None

    anchor_table = random.choice(available_anchors)
    anchor_pred = random.choice(ANCHORS[anchor_table])
    where_clauses.append(anchor_pred)

    # 3️⃣ movie_info value filtering (ONLY for genres)
    if (
        "movie_info" in joined_tables and
        "info_type" in joined_tables and
        "info_type.info IN ('genres', 'rating', 'votes')" in where_clauses
    ):
        if random.random() < 0.5:
            where_clauses.append("info_type.info = 'genres'")
            where_clauses.append(
                "movie_info.info IN ('Drama', 'Comedy', 'Action', 'Thriller')"
            )

    # 4️⃣ Soft filters
    for t in joined_tables:
        if t in SOFT_FILTERS and random.random() < 0.3:
            where_clauses.append(random.choice(SOFT_FILTERS[t]))

    # -------------------------------------------------
    # SELECT / GROUP BY
    # -------------------------------------------------
    select_cols = []
    group_by_cols = []

    is_agg = random.random() < 0.7

    if is_agg:
        select_cols.append("COUNT(*)")
        select_cols.append("title.production_year")
        group_by_cols.append("title.production_year")
        where_clauses.append("title.production_year IS NOT NULL")
    else:
        select_cols.append("DISTINCT title.title")

    query = f"SELECT {', '.join(select_cols)} FROM title "
    query += " ".join(join_clauses)

    if where_clauses:
        query += " WHERE " + " AND ".join(where_clauses)

    if is_agg:
        query += " GROUP BY " + ", ".join(group_by_cols)
        if random.random() < 0.3:
            query += " HAVING COUNT(*) > 1"

    if random.random() < 0.5:
        query += " ORDER BY 1 DESC"

    if random.random() < 0.5:
        query += f" LIMIT {random.choice([10, 50, 100, 500])}"

    return query + ";"

# -------------------------------------------------
# Main Loop
# -------------------------------------------------

seen = set()
with open(out_file, "w") as f:
    while len(seen) < NUM_QUERIES:
        q = generate_query()
        if not q:
            continue
        h = hashlib.md5(q.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            f.write(q + "\n")
            if len(seen) % 50 == 0:
                print(f"  ... generated {len(seen)} queries")

print(f"✅ Generated {NUM_QUERIES} Polished Research-Grade queries → {out_file}")
