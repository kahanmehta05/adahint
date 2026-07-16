import random
import hashlib
import os
import sys

# -------------------------------------------------
# Config
# -------------------------------------------------
try:
    from config import NUM_QUERIES, RANDOM_SEED, OUTPUT_BASE_DIR
except ImportError:
    NUM_QUERIES = 100
    RANDOM_SEED = 42
    OUTPUT_BASE_DIR = "./results"

random.seed(RANDOM_SEED)

# Setup Output Directory
out_dir = os.path.join(OUTPUT_BASE_DIR, "imdb")
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, "queries.sql")

print(f"🚀 Generating {NUM_QUERIES} Research-Grade IMDb queries (Fixed Plan Rows)...")

# -------------------------------------------------
# 1. Schema & Domains (JOB Compatible)
# -------------------------------------------------
TABLES = {
    "title": ["production_year", "title"],
    "name": ["gender", "name"],
    "kind_type": ["kind"],
    "role_type": ["role"],
    "company_name": ["country_code", "name"],
    "movie_info": ["info"],
    "info_type": ["info"],
    "keyword": ["keyword"],
    "cast_info": ["role_id"],         
    "movie_companies": ["company_id"],
    "movie_keyword": ["keyword_id"],  
}

# Graph Edges (Adjacency List)
JOINS = [
    ("title", "id", "cast_info", "movie_id"),
    ("cast_info", "person_id", "name", "id"),
    ("cast_info", "role_id", "role_type", "id"),
    ("title", "id", "movie_info", "movie_id"),
    ("movie_info", "info_type_id", "info_type", "id"),
    ("title", "id", "movie_keyword", "movie_id"),
    ("movie_keyword", "keyword_id", "keyword", "id"),
    ("title", "id", "movie_companies", "movie_id"),
    ("movie_companies", "company_id", "company_name", "id"),
    ("title", "kind_id", "kind_type", "id"),
]

# Semantic Domains
DOMAINS = {
    "kind": ["'movie'", "'tv series'", "'episode'", "'video game'"],
    "role": ["'actor'", "'actress'", "'director'", "'producer'"],
    "info_types": ["'genres'", "'rating'", "'votes'", "'languages'"], 
    "info_values": ["'Drama'", "'Comedy'", "'Horror'", "'Thriller'", "'Action'"],
    "country_code": ["'[us]'", "'[gb]'", "'[in]'", "'[fr]'", "'[jp]'"],
    "gender": ["'m'", "'f'"],
    "keyword": ["'murder'", "'police'", "'love'", "'death'"]
}

# -------------------------------------------------
# 2. Correlated Predicate Logic (FIXED: Selective Filtering)
# -------------------------------------------------
def generate_predicates(used_tables):
    where = []
    
    # 1. Decide Selectivity Mode
    # Low = Millions of rows (Broad or No filters)
    # Med = Thousands of rows (1 filter)
    # High = 1 row (Many filters)
    selectivity = random.choice(["low", "low", "med", "med", "high"]) 

    # If LOW selectivity, stop early! (Crucial fix for "plan_rows=1")
    if selectivity == "low":
        # 50% chance to add a broad year filter, otherwise NO WHERE clause
        if "title" in used_tables and random.random() < 0.5:
             where.append("title.production_year > 1995")
        return where

    filter_added = False

    # A. Title Filter (Range vs Equality)
    if "title" in used_tables:
        # Only add if we need high selectivity or haven't filtered yet
        if (selectivity == "high") or (not filter_added):
            if random.random() < 0.6:
                val = random.randint(1990, 2022) # Dense data range
                op = "=" if selectivity == "high" else ">"
                where.append(f"title.production_year {op} {val}")
                filter_added = True

    # B. Info Filter (Genres)
    if "movie_info" in used_tables and "info_type" in used_tables:
        # In Medium mode, stop if we already have a filter
        if (selectivity == "high") or (not filter_added):
            if random.random() < 0.6:
                where.append("info_type.info = 'genres'")
                where.append(f"movie_info.info = {random.choice(DOMAINS['info_values'])}")
                filter_added = True

    # C. Kind / Role / Country (Only in High mode or if still empty)
    if (selectivity == "high") or (not filter_added):
        
        if "kind_type" in used_tables and random.random() < 0.4:
            where.append(f"kind_type.kind = {random.choice(DOMAINS['kind'])}")
            filter_added = True

        if "role_type" in used_tables and random.random() < 0.4:
            where.append(f"role_type.role = {random.choice(DOMAINS['role'])}")
            filter_added = True
            
        if "company_name" in used_tables and random.random() < 0.4:
            where.append(f"company_name.country_code = {random.choice(DOMAINS['country_code'])}")
            filter_added = True

    return where

# -------------------------------------------------
# 3. Main Query Generator
# -------------------------------------------------
def generate_query():
    used_tables = set()
    joins_list = []

    # --- Bias: Start with 'title' 85% of time ---
    if random.random() < 0.85:
        base_table = "title"
    else:
        valid_starts = ["title", "cast_info", "movie_info", "movie_companies"]
        base_table = random.choice(valid_starts)
    
    used_tables.add(base_table)

    # --- Depth: 90% normal (2-6 joins), 10% massive (6-8 joins) ---
    if random.random() < 0.9:
        target_joins = random.randint(2, 6)
    else:
        target_joins = random.randint(6, 8)

    # --- Random Walk Expansion ---
    while len(joins_list) < target_joins:
        candidates = []
        for j in JOINS:
            t1, c1, t2, c2 = j
            if t1 in used_tables and t2 not in used_tables:
                candidates.append((t1, c1, t2, c2))
            elif t2 in used_tables and t1 not in used_tables:
                candidates.append((t2, c2, t1, c1))
        
        if not candidates: break
        
        t_ex, c_ex, t_new, c_new = random.choice(candidates)
        joins_list.append(f"JOIN {t_new} ON {t_ex}.{c_ex} = {t_new}.{c_new}")
        used_tables.add(t_new)

    # --- Projection & Aggregation ---
    select_exprs = []
    group_by_cols = []
    num_aggs = 0
    
    is_agg_query = random.random() < 0.4

    for t in used_tables:
        col = random.choice(TABLES[t])
        
        if is_agg_query:
            if "year" in col or "id" in col:
                # METRIC
                agg = random.choice(["COUNT", "MAX", "MIN", "AVG", "SUM"])
                if agg in ["SUM", "AVG"] and "id" in col: agg = "COUNT" 
                if agg == "SUM" and "year" in col: agg = "COUNT"

                select_exprs.append(f"{agg}({t}.{col})")
                num_aggs += 1
            else:
                # DIMENSION
                select_exprs.append(f"{t}.{col}")
                group_by_cols.append(f"{t}.{col}")
        else:
            select_exprs.append(f"{t}.{col}")

    if not select_exprs: select_exprs.append("COUNT(*)")
    if is_agg_query and num_aggs == 0: select_exprs.append("COUNT(*)")

    query = f"SELECT {', '.join(select_exprs)} FROM {base_table} " + " ".join(joins_list)

    # --- Where Clause ---
    preds = generate_predicates(used_tables)
    if preds:
        query += " WHERE " + " AND ".join(preds)

    # --- Group By / Having ---
    if is_agg_query and group_by_cols:
        query += " GROUP BY " + ", ".join(group_by_cols)
        if random.random() < 0.3:
            query += f" HAVING COUNT(*) > {random.randint(5, 50)}"

    # --- ORDER BY (Strict Safety Logic) ---
    has_order_by = False
    if random.random() < 0.4:
        if is_agg_query:
            # FIX: Only sort by columns present in the GROUP BY clause
            if group_by_cols:
                query += f" ORDER BY {group_by_cols[0]} DESC"
                has_order_by = True
        else:
            # Standard queries can sort by title.production_year freely
            if "title" in used_tables:
                query += " ORDER BY title.production_year DESC"
                has_order_by = True

    # --- Limit (Strict Determinism Logic) ---
    if random.random() < 0.6:
        # If we have limit, we MUST have order by
        if not has_order_by:
             if is_agg_query and group_by_cols:
                 query += f" ORDER BY {group_by_cols[0]} DESC"
             elif "title" in used_tables:
                 query += " ORDER BY title.production_year DESC"
             else:
                 query += " ORDER BY 1"
        
        query += f" LIMIT {random.choice([10, 50, 100, 500])}"

    return query + ";"

# -------------------------------------------------
# Execution Loop
# -------------------------------------------------
seen = set()
with open(out_file, "w") as f:
    while len(seen) < NUM_QUERIES:
        try:
            q = generate_query()
            h = hashlib.md5(q.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                f.write(q + "\n")
                if len(seen) % 10 == 0:
                    print(f"  ... generated {len(seen)} queries")
        except Exception:
            continue

print(f"✅ Generated {NUM_QUERIES} Research-Grade queries → {out_file}")
