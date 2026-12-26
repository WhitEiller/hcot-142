"""Extract graph counts from read-only databases or compare two sets of counts."""
import argparse
import csv
import gzip
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

METHODS = ("LCoT2Tree", "Mapping the Minds", "CoT2Graph", "CoT2DAG")
EXTRA = "Graph-Based CoT Pruning"


def metrics(nodes, edges):
    ids = set(nodes)
    if isinstance(edges, dict):
        edges = [(src, dst) for src in edges for dst in edges[src]]
    pairs = {(src, dst) for src, dst, *_ in edges if src in ids and dst in ids and src != dst}
    return len(ids), len(pairs), len({frozenset(pair) for pair in pairs})


def extract(database, cutoff):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rid", "tier", "method", "nodes", "directed", "unique_pairs", "sequence"])
    query = "SELECT g.rid,g.tier,g.method,g.n,g.graph,g.rowid FROM graphs g"
    if cutoff is not None:
        query += " JOIN times t ON t.rid=g.rid AND t.method=g.method WHERE t.ended<=?"
    else:
        query += " WHERE 1=1"
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for rid, tier, method, count, blob, seq in db.execute(
                query + " AND g.n>0 ORDER BY g.rowid", () if cutoff is None else (cutoff,)):
            graph = json.loads(gzip.decompress(blob))
            counts = metrics(graph["nodes"], graph["edges"])
            if counts[0] != count:
                raise ValueError(f"Graph count mismatch at {rid}, {tier}, {method}")
            writer.writerow([rid, tier, method, *counts, seq])


def load_counts(source, budget=None):
    rows = defaultdict(dict)
    with source.open(encoding="utf-8-sig") as stream:
        for record in csv.DictReader(stream):
            key = int(record["rid"]), record["tier"]
            method = record["method"]
            if method in rows[key]:
                raise ValueError(f"Duplicate {key} {method}")
            rows[key][method] = tuple(int(record[field]) for field in
                                      ("nodes", "directed", "unique_pairs", "sequence"))
    if budget:
        for group in ("verified", "review"):
            with (budget / (group + ".jsonl")).open(encoding="utf8") as stream:
                for line in stream:
                    record = json.loads(line)
                    key = record["row_id"], record["tier"]
                    if key in rows:
                        graph = record["reasoning_dag"]
                        nodes = {node["id"] for node in graph["nodes"] if node["type"] == "step"}
                        edges = [(edge["source"], edge["target"]) for edge in graph["edges"]]
                        rows[key]["CoT2DAG"] = (*metrics(nodes, edges), 0)
    return [row for row in rows.values() if all(name in row for name in METHODS)]


def compare(math, openr1, historical, budget):
    if not math or not openr1:
        raise ValueError("No shared sample in one or both datasets")
    math_nodes = math
    if historical:
        complete = [row for row in math if EXTRA in row]
        math_nodes = sorted(complete, key=lambda row: max(value[3] for value in row.values()))[:225]
        if (len(math_nodes), len(math), len(openr1)) != (225, 1201, 17) or max(
                value[3] for row in math_nodes for value in row.values()) != 1658:
            raise ValueError("Historical snapshot mismatch. Use default mode on new runs.")
    if historical:
        stats = json.loads((budget / "summary.json").read_text(encoding="utf8"))["statistics"]["overall"]
        print(f"Historical CoT2DAG Math-CoT edges use all {stats['paths']} graphs.", file=sys.stderr)
    print(f"Math-CoT nodes n={len(math_nodes)}, baseline edges n={len(math)}. OpenR1 n={len(openr1)}",
          file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Method", "Math-CoT nodes", "OpenR1 nodes", "Math-CoT edges", "OpenR1 edges"])
    for method in METHODS:
        edge = 2 if method == "Mapping the Minds" else 1
        fields = [(math_nodes, 0), (openr1, 0), (math, edge), (openr1, 1 if historical else edge)]
        values = [mean(row[method][index] for row in rows) for rows, index in fields]
        if historical and method == "CoT2DAG":
            values[2] = stats["edges"] / stats["paths"]
        writer.writerow([method, *(f"{value:.2f}" for value in values)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("extract")
    export.add_argument("database", type=Path)
    export.add_argument("--until", type=int, help="Unix timestamp for OpenR1 only")
    table = commands.add_parser("table")
    table.add_argument("mathcot", type=Path)
    table.add_argument("v5", type=Path)
    table.add_argument("openr1", type=Path)
    table.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.database, args.until)
    else:
        compare(load_counts(args.mathcot, args.v5), load_counts(args.openr1), args.historical, args.v5)
