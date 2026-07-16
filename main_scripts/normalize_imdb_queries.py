import re

INPUT_FILE = "outputs/imdb/queries.sql"
OUTPUT_FILE = "outputs/imdb/queries_select_newline.sql"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    text = f.read()

# Insert a newline before SELECT if it is not already at line start
# (?i)        -> case-insensitive
# (?<!\n)     -> SELECT not already preceded by newline
# \bSELECT\b  -> whole word SELECT
text = re.sub(
    r"(?i)(?<!\n)\bSELECT\b",
    r"\nSELECT",
    text
)

# Clean up: remove accidental multiple blank lines
text = re.sub(r"\n{3,}", "\n\n", text)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(text)

print("Normalization complete.")
print(f"Output written to: {OUTPUT_FILE}")
