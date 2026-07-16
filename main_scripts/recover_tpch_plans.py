import psycopg2
import json
import os

# =========================
# CONFIGURATION
# =========================
DB_CONFIG = {
    "dbname": "mytpch",       # CHANGE THIS if different
    "user": "postgres",     # CHANGE THIS
    "password": "password", # CHANGE THIS
    "host": "localhost",
    "port": "5432"
}

# The specific SQLs that failed (Hardcoded to avoid file errors)
MISSING_QUERIES = {
    1283: "SELECT orders.o_custkey, MAX(lineitem.l_orderkey), customer.c_acctbal FROM customer JOIN orders ON customer.c_custkey = orders.o_custkey JOIN lineitem ON orders.o_orderkey = lineitem.l_orderkey WHERE orders.o_orderkey > 54930 GROUP BY orders.o_custkey, customer.c_acctbal LIMIT 32;",
    1931: "SELECT orders.o_custkey, SUM(lineitem.l_extendedprice), MAX(supplier.s_suppkey), customer.c_acctbal FROM orders JOIN customer ON orders.o_custkey = customer.c_custkey JOIN lineitem ON orders.o_orderkey = lineitem.l_orderkey JOIN supplier ON lineitem.l_suppkey = supplier.s_suppkey GROUP BY orders.o_custkey, customer.c_acctbal LIMIT 24;",
    5095: "SELECT orders.o_custkey, AVG(lineitem.l_quantity), customer.c_acctbal FROM customer JOIN orders ON customer.c_custkey = orders.o_custkey JOIN lineitem ON orders.o_orderkey = lineitem.l_orderkey GROUP BY orders.o_custkey, customer.c_acctbal LIMIT 47;",
    7858: "SELECT orders.o_custkey, AVG(lineitem.l_quantity), customer.c_acctbal FROM customer JOIN orders ON customer.c_custkey = orders.o_custkey JOIN lineitem ON orders.o_orderkey = lineitem.l_orderkey WHERE lineitem.l_orderkey > 81336 GROUP BY orders.o_custkey, customer.c_acctbal LIMIT 47;",
    9287: "SELECT orders.o_orderkey, lineitem.l_orderkey, customer.c_custkey FROM orders JOIN customer ON orders.o_custkey = customer.c_custkey JOIN lineitem ON orders.o_orderkey = lineitem.l_orderkey WHERE lineitem.l_orderkey > 55897 LIMIT 13;",
    9449: "SELECT orders.o_custkey, SUM(lineitem.l_orderkey), SUM(part.p_retailprice), customer.c_acctbal FROM orders JOIN lineitem ON orders.o_orderkey = lineitem.l_orderkey JOIN customer ON orders.o_custkey = customer.c_custkey JOIN part ON lineitem.l_partkey = part.p_partkey GROUP BY orders.o_custkey, customer.c_acctbal LIMIT 29;"
}

# Output file (we will append to this)
OUTPUT_FILE = "outputs/tpch/recovered_plans.jsonl"

# =========================
# RECOVERY LOGIC
# =========================
def fetch_plan(cursor, sql):
    """Asks Postgres for the JSON plan without executing."""
    try:
        cursor.execute(f"EXPLAIN (FORMAT JSON) {sql}")
        result = cursor.fetchone()
        if result:
            return result[0][0] # Postgres returns [[{plan}]]
        return None
    except Exception as e:
        print(f"❌ Error getting plan: {e}")
        return None

def main():
    # 1. Connect to DB
    print("Connecting to Database...")
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        print("✅ Connected.")
    except Exception as e:
        print(f"❌ Connection Failed: {e}")
        print("   Check your DB_CONFIG password/user in the script.")
        return

    # 2. Fetch & Append
    print(f"Appending plans to {OUTPUT_FILE}...")
    
    # Check if file exists first
    if not os.path.exists(OUTPUT_FILE):
        print(f"⚠️ Warning: {OUTPUT_FILE} does not exist. Creating new file.")

    with open(OUTPUT_FILE, 'a') as f: # 'a' for Append mode
        for qid, sql in MISSING_QUERIES.items():
            print(f"   -> Recovering Plan for Query {qid}...", end=" ")
            
            plan_json = fetch_plan(cur, sql)
            
            if plan_json:
                # Format exactly like your collector script
                record = {
                    "query_id": qid,
                    "query_text": sql,
                    "plan": plan_json
                }

                f.write(json.dumps(record) + "\n")
                print("✅ Saved.")
            else:
                print("❌ Failed.")

    conn.close()
    print("\n🎉 Recovery Complete.")

if __name__ == "__main__":
    main()
