"""Recompute published numbers from saved decisions and chain scores."""
import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
results = root / "mi-distillation" / "results"
summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
with (results / "by_question.csv").open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == len({row["unique_id"] for row in rows}) == 500
for method in ("baseline", "random", "mi"):
    rates = []
    for repeat in range(1, 5):
        decisions = [int(row[f"{method}_run{repeat}"]) for row in rows]
        assert set(decisions) <= {0, 1}
        rates.append(sum(decisions) / 5)
    assert rates == summary[method]["per_run"]
    mean = sum(rates) / len(rates)
    assert math.isclose(mean, summary[method]["mean"])
    print(method, f"{mean:.2f}%")

scores = json.loads((root / "receval" / "scores.json").read_text(encoding="utf-8"))
gold, negated = scores["gold"], scores["negated"]
assert len(gold) == len(negated) == scores["n"] == 340
for metric in ("intra", "inter", "info"):
    assert all(math.isfinite(row[metric]) for row in gold + negated)
    difference = sum((original[metric] > altered[metric]) - (original[metric] < altered[metric])
                     for original in gold for altered in negated)
    coefficient = difference / (len(gold) * len(negated))
    assert math.isclose(coefficient, scores[f"{metric}_somers_d"])
    print(metric, f"{coefficient:.4f}")
