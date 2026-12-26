import gzip
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
tiers = ["easy","middle","hard"]
keys = set()
with (root/"02_rewrites/math-cot-three-way.jsonl").open(encoding="utf8") as stream:
    for line in stream:
        row = json.loads(line)
        for tier in row["rewrites"]:
            key = (row["row_id"],tier)
            assert key not in keys and tier in tiers
            keys.add(key)
assert len(keys)==30000
totals, sizes = Counter(), Counter()
with gzip.open("paths.jsonl.gz","wt",encoding="utf8",compresslevel=4) as out:
    for group in ["verified","review"]:
        for name in ["dag.json","failed.jsonl"]:
            for line in (root/"03_dag"/group/name).open(encoding="utf8"):
                item = json.loads(line)
                tier = item["tier"]
                keys.remove((item["row_id"],tier))
                assert item["prediction"] == "\n\n".join(item["thoughts_list"].values())
                graph = item.get("reasoning_dag")
                record = {field:item[field] for field in ["row_id","tier","question","prediction","source_status","segmentation","tag"]}
                record["ours"] = None
                if graph:
                    nodes = [node for node in graph["nodes"] if node["type"]=="step" and node["text"].strip()]
                    assert nodes and len(nodes)==graph["construction"]["semantic_node_count"]
                    record["ours"] = len(nodes)
                    totals[tier] += len(nodes)
                    sizes[tier] += 1
                else:
                    record["failure"]=item["error"]
                print(json.dumps(record,ensure_ascii=False),file=out)
assert not keys
print(sizes,totals, {tier:totals[tier]/sizes[tier] for tier in tiers},sum(totals.values())/sum(sizes.values()))
