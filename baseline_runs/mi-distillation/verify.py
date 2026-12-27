import json, math, sys
from pathlib import Path
from collections import defaultdict

folder=Path(sys.argv[1] if len(sys.argv)>1 else "results")
def read(name):
    return json.loads((folder/(name+".json")).read_text(encoding="utf-8"))

train=read("train")
test=read("test")
assert len(train)==48 and len(test)==500
assert not {row["problem"] for row in train} & {row["problem"] for row in test}
pool={}
for lam in [0.,.2,.4,.6,.8,1.]:
    data=read(f"teacher_{lam:.1f}")
    assert [row["unique_id"] for row in data]==[row["unique_id"] for row in train]
    for row in data:
        assert row["lam"]==lam
        if row["correct"] and not row["truncated"]:
            pool[(row["unique_id"],lam)]=row["cot_response"]
scored=read("scores")
assert len(pool)==len(scored)>0
assert {(row["unique_id"],row["lam"]):row["cot_response"] for row in scored}==pool
groups=defaultdict(list)
for row in scored:
    assert row["lss_alpha"]==4 and 0<=row["lss_score"]<=1
    assert math.isclose(row["lss_numerator"]/row["lss_denominator"],row["lss_score"],rel_tol=2e-6)
    groups[row["unique_id"]].append(row)
best=read("selected_mi")
control=read("selected_random")
assert len(best)==len(control)==len(groups)
assert [row["unique_id"] for row in best]==[row["unique_id"] for row in control]
assert {row["unique_id"] for row in best}==set(groups)
for first,second in zip(best,control):
    options=groups[first["unique_id"]]
    assert first==max(options,key=lambda row: row["lss_score"])
    assert second in options
summary=read("summary")
for tag in ("baseline","mi","random"):
    runs=[read(f"{tag}_run{repeat}") for repeat in range(1,5)]
    for run in runs:
        assert [row["unique_id"] for row in run]==[row["unique_id"] for row in test]
    predictions=sum(runs,[])
    correct=sum(row["correct"] for row in predictions)
    assert correct==summary[tag]["correct"]
    if tag!="baseline":
        history=read("training_"+tag)
        for epoch in (1,2,3):
            assert sum(step["examples"] for step in history if step["epoch"]==epoch)==len(groups)
        assert all(math.isfinite(step["loss"]) and math.isfinite(step["grad_norm"]) for step in history)
    print(tag,correct,"/",len(predictions))
print("Verified",len(pool),"eligible trajectories,",len(groups),"questions, six teachers and matched evaluation")
