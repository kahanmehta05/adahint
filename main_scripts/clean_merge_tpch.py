import json
import os
import glob

# =========================
# CONFIGURATION
# =========================
SCHEMA_DIR = "outputs/tpch"
# The script will output the FINAL clean file here:
OUTPUT_FILE = os.path.join(SCHEMA_DIR, "plan_jsonl_planner_only.jsonl")

def main():
    print(f"Scanning {SCHEMA_DIR} for JSONL files...")
    
    final_records = {}
    
    # Read ALL .jsonl files in the folder (original and recovered)
    files = glob.glob(os.path.join(SCHEMA_DIR, "*.jsonl"))
    
    for file_path in files:
        # Don't read the file we are writing to (if it exists)
        if os.path.abspath(file_path) == os.path.abspath(OUTPUT_FILE):
            continue

        print(f" -> Reading: {os.path.basename(file_path)}")
        try:
            with open(file_path, 'r') as f:
                for line in f:
                    if not line.strip(): continue
                    try:
                        record = json.loads(line)
                        qid = str(record['query_id'])
                        plan = record.get('plan')
                        
                        # LOGIC:
                        # 1. If new QID, keep it.
                        # 2. If existing QID has NULL plan, but this one is VALID, overwrite it.
                        if qid not in final_records:
                            final_records[qid] = record
                        elif final_records[qid].get('plan') is None and plan is not None:
                            final_records[qid] = record
                                
                    except json.JSONDecodeError:
                        continue
        except Exception:
            pass

    # Save Final File
    print(f"\nWriting {len(final_records)} unique queries to: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w') as f:
        for qid in sorted(final_records.keys(), key=lambda x: int(x)):
            f.write(json.dumps(final_records[qid]) + "\n")
            
    print("✅ Done. Dataset is clean.")

if __name__ == "__main__":
    main()
