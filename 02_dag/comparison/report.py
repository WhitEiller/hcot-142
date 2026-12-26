import csv
import gzip
import json
import sqlite3
from pathlib import Path
from collections import Counter
from statistics import mean

methods = ("LCoT2Tree","Mapping the Minds","CoT2Graph","CoT2DAG")
tiers = ("easy","middle","hard")

def inputs():
    with gzip.open("paths.jsonl.gz","rt",encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)

def summarize():
    db = sqlite3.connect("results.db", timeout=60)
    values = {}
    attempted = Counter()
    for row in inputs():
        key = row["row_id"],row["tier"]
        assert key not in values
        values[key] = {}
        if row["ours"]:
            values[key][methods[-1]] = row["ours"]
    assert len(values)==30000
    if db.execute("select 1 from sqlite_master where name='graphs'").fetchone():
        for rid,tier,name,count in db.execute("select rid,tier,method,n from graphs"):
            attempted[name] += 1
            if count:
                values[rid,tier][name] = count
    db.close()
    common = {key:row for key,row in values.items() if all(name in row for name in methods)}
    complete = all(attempted[name]==len(values) for name in methods[:-1])
    output = "final" if complete else "progress"
    with open(output+"_matched.csv","w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_id","tier",*methods])
        for (rid,tier),row in sorted(common.items()):
            writer.writerow([rid,tier,*[row[name] for name in methods]])
    def stats(rows,name):
        data = [([row[name] for (_,level),row in rows.items() if level==tier and name in row]) for tier in (*tiers,None)]
        data[-1] = [row[name] for row in rows.values() if name in row]
        return [round(mean(numbers),5) if numbers else None for numbers in data]
    counts = Counter(level for _,level in common)
    table = {name:stats(common,name) for name in methods}
    status = dict(all_attempted=complete,attempted=attempted,success={name:sum(name in row for row in values.values()) for name in methods},common=len(common),by_tier=counts,columns=[*tiers,"overall"],shared_means=table,ours_before_intersection=stats(values,methods[-1]))
    print(json.dumps(status,ensure_ascii=False))
    Path(output+".json").write_text(json.dumps(status,indent=2))
    with open(output+".csv","w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Method",*tiers,"overall"])
        for name in methods:
            writer.writerow([name,*table[name]])

if __name__=="__main__":
    summarize()
