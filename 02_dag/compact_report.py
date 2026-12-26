"""Run next to the baseline experiment's report.py and results.db."""
import csv
import gzip
import hashlib
import sqlite3
from statistics import mean

from report import inputs, methods, tiers


def main():
    with gzip.open("compact_counts.csv.gz", "rt") as stream:
        counts = {(int(row["row_id"]), row["tier"]): row for row in csv.DictReader(stream)}
    values = {}
    for row in inputs():
        if not row["ours"]:
            continue
        key = row["row_id"], row["tier"]
        entry = counts.pop(key)
        if (row["ours"] != int(entry["before"]) or
                entry["input_sha256"] != hashlib.sha256(row["prediction"].encode()).hexdigest()):
            raise ValueError(f"Input mismatch for {key}")
        values[key] = {methods[-1]: row["ours"], "Compact": int(entry["after"])}
    if counts:
        raise ValueError("Unexpected IDs in compact counts")
    with sqlite3.connect("file:results.db?mode=ro", uri=True, timeout=30) as db:
        for rid, tier, method, count in db.execute("SELECT rid,tier,method,n FROM graphs WHERE n>0"):
            if (rid, tier) in values:
                values[rid, tier][method] = count
    common = [(tier, row) for (_, tier), row in values.items() if all(name in row for name in methods)]
    groups = [[row for level, row in common if level == tier] for tier in tiers]
    groups.append([row for _, row in common])
    print("validated", len(values), "matched", [len(group) for group in groups])
    with open("compact_matched.csv", "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["method", *tiers, "overall"])
        for method in (*methods, "Compact"):
            stats = [round(mean(row[method] for row in group), 4) if group else None for group in groups]
            print(method, stats)
            writer.writerow([method, *stats])


if __name__ == "__main__":
    main()
