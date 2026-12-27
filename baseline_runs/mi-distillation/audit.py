import collections
import csv
import json
import math
import statistics
from pathlib import Path
import sys
import random

root=Path(sys.argv[1] if len(sys.argv)>1 else "results")
def load(name):
    return json.loads((root/(name+".json")).read_text(encoding="utf-8"))

summary=load("summary")
test=load("test")
tables={}
for method in ["mi","random","baseline"]:
    runs=[load(f"{method}_run{repeat}") for repeat in range(1,5)]
    tables[method]=runs
    means=[sum(row["correct"] for row in run)/5 for run in runs]
    assert all(math.isclose(observed,expected) for observed,expected in zip(means,summary[method]["per_run"]))
    assert math.isclose(statistics.mean(means),summary[method]["mean"])
    assert math.isclose(statistics.pstdev(means),summary[method]["std"])
    assert len(set(row["unique_id"] for row in test))==500
    print(method,means,round(statistics.mean(means),3),round(statistics.pstdev(means),3))

with (root/"by_question.csv").open("w",encoding="utf-8-sig",newline="") as handle:
    writer=csv.writer(handle)
    writer.writerow(["unique_id","level","subject"]+[f"{tag}_run{repeat}" for tag in tables for repeat in range(1,5)])
    differences=collections.defaultdict(list)
    for index,item in enumerate(test):
        vector={tag:[int(run[index]["correct"]) for run in runs] for tag,runs in tables.items()}
        writer.writerow([item["unique_id"],item["level"],item["subject"]]+sum(vector.values(),[]))
        for control in ["baseline","random"]:
            differences[control].append(25*(sum(vector["mi"])-sum(vector[control])))
bounds={}
for control,values in differences.items():
    rng=random.Random(42)
    deltas=sorted(sum(rng.choices(values,k=500))/500 for _ in range(10000))
    bounds[control]={"difference_pp":statistics.mean(values),"lower_pp":deltas[249],"upper_pp":deltas[9749]}
print(bounds)
(root/"bootstrap.json").write_text(json.dumps(bounds,indent=2))
with (root/"by_level.csv").open("w",encoding="utf-8-sig",newline="") as handle:
    writer=csv.writer(handle)
    writer.writerow(["level","questions"]+[tag+"_pct" for tag in tables])
    for level in range(1,6):
        indices=[index for index,row in enumerate(test) if row["level"]==level]
        writer.writerow([level,len(indices)]+[round(25*sum(run[index]["correct"] for run in runs for index in indices)/len(indices),2) for runs in tables.values()])
