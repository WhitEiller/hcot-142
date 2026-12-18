"""Resumable CoT2DAG generation on a local llama.cpp server, one dataset at a time."""
import argparse
import concurrent.futures as cf
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import time

import requests

import build_dag as dag
from split_thought import split_text, split_words
from visualize_dag import layout_dag

API = "http://127.0.0.1:8000"
MODEL = "Qwen4-35B-A3B-Uncensored-Q4_K_M"
TIERS = ("easy", "middle", "hard")
DATASETS = {"mathcot": "math-cot-rewrite", "openr1": "openr1-math-rewrite"}
GROUPS = ("verified", "review")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def candidates(base, name, group):
    path = base / DATASETS[name] / "dataset" / (group + "-triplets.jsonl")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for tier in TIERS:
                source = row["rewrites"][tier]
                response = source.get("response") or {}
                steps = response.get("steps") or []
                if steps:
                    parts = [step["text"].strip() for step in steps]
                else:
                    text = (source.get("raw") or "").strip()
                    text = re.split(r"(?im)^\s*\**Final(?: Answer)?\s*:", text)[0].strip()
                    parts = split_text(text, split_words)
                yield {
                    "tag": f"{name}-{row['row_id']}-{tier}", "row_id": row["row_id"],
                    "dataset": name, "tier": tier, "source_group": group,
                    "source_status": source["status"], "answer_validation": source.get("answer_validation"),
                    "question": row["question"], "answer": row["gold_answer"],
                    "generated_answer": response.get("final_answer"),
                    "segmentation": "steps" if steps else "raw_fallback",
                    "prediction": "\n\n".join(parts),
                    "thoughts_list": {str(i): part for i, part in enumerate(parts)},
                }


def query(prompt, retry):
    body = dict(model=MODEL, messages=[{"role": "user", "content": prompt}],
                stream=False, temperature=0.15 if retry else 0,
                max_tokens=3072, chat_template_kwargs={"enable_thinking": False},
                cache_prompt=False, response_format={"type": "json_object"})
    while True:
        try:
            r = requests.post(API + "/v1/chat/completions", json=body, timeout=(5, 240))
            if r.status_code not in (429, 502, 503, 504):
                break
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(15)
    if not r.ok:
        raise ValueError(f"HTTP {r.status_code}: {r.text[:220]}")
    obj = r.json()
    if obj["choices"][0]["finish_reason"] != "stop":
        raise ValueError("Incomplete model output")
    return dag.extract_json_object(obj["choices"][0]["message"]["content"]), obj["usage"]


def build(item):
    """Use repository graph/proof construction and constrain the two JSON passes."""
    sources = dag.source_reasoning_units(item)
    phase = 0
    units = {}
    attempts = []
    def complete(prompt):
        nonlocal phase, units
        phase += 1
        if phase == 1:
            # Keep original formulae, deriving node text from the model's contiguous groups.
            prompt = prompt.rsplit("Return only JSON:", 1)[0] + """
Return only {"nodes":[{"sources":[1],"parents":[]},{"sources":[2,3],"parents":[1]}]}.
Each entry in nodes is one semantic node, numbered from 1 by position.
sources lists source fragment numbers for this node (integers).
parents lists DIRECT parent NODE numbers, not source numbers (integers).
The example is illustrative. Cover every source exactly once. Do not output text.
For sibling calculations using the same earlier premise, link both to that premise,
not to one another. Include each numeric operand's provider in a final calculation.
If two steps individually compute different quantities, keep them separate.
Tests for dependencies: if you hide an earlier calculation but the current step can still
be performed from the question and other stated inputs, omit that edge. An alternative
derivation that recomputes the answer independently does not depend on the main answer.
"""
        elif phase == 2:
            prompt = prompt.rsplit("Return only JSON:", 1)[0] + """
Output ONLY {"endpoints":[4]} using integer node numbers. The example is illustrative.
Include only nodes actually obtaining the final result or a fully evaluated equivalent.
Never list intermediate premises, even when needed. Never list all ancestors.
If later checks merely confirm the result, keep only the first conclusive node.
Include an independent alternative derivation only if it also reaches the answer.
If the answer is not established by any node, return an empty endpoints array.
"""
        error = ""
        for attempt in range(3):
            attempts.append(phase)
            try:
                raw, usage = query(prompt + error, attempt)
                if phase == 1:
                    nodes, parents = [], {}
                    for i, entry in enumerate(raw["nodes"], 1):
                        group, refs = entry["sources"], entry["parents"]
                        ids = [f"s{j}" for j in group]
                        nodes.append(dict(id=f"v{i}", source_ids=ids,
                                          text="\n".join(sources[k] for k in ids)))
                        parents[f"v{i}"] = [f"v{p}" for p in refs]
                    units, _ = dag.validate_semantic_nodes(nodes, sources)
                    dag.validate_dependencies(parents, units)
                    raw = dict(semantic_nodes=nodes, dependencies=parents)
                elif phase == 2:
                    ends = ["v" + str(i).removeprefix("v") for i in raw["endpoints"]]
                    if not ends:
                        raise ValueError("No complete answer endpoint")
                    if len(units) > 1 and len(set(ends)) == len(units):
                        raise ValueError("All nodes marked as endpoints. Return only final conclusions.")
                    raw = dict(answer_support_nodes=ends)
                    dag.validate_answer_support(raw, units)
                else:
                    dag.validate_path_selection(raw, json.loads(
                        prompt.split("\nCandidate proofs:\n")[-1].rsplit("\n\nReturn only JSON:", 1)[0]))
                return encode(raw), usage
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                if attempt == 2:
                    raise
                error = "\nCheck your output carefully. Last validation issue: " + str(exc)[:150]
        raise RuntimeError("No valid output")

    graph = dag.induce_reasoning_dag(item, completion=complete)
    layout_dag(graph)
    graph["construction"].update(model=MODEL, slot_context=12000, node_text="joined_sources",
                                 request_attempts=len(attempts))
    return graph


def work(item):
    try:
        graph = build(item)
        status = "ok"
        # Cases without validated gold matches remain separate irrespective of DAG success.
        if item["source_status"] != "accepted":
            status = "review"
        item["reasoning_dag"] = graph
    except Exception as exc:
        status = "failed"
        item["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return status, encode(item)


def export(db, folder, dataset, group):
    folder.mkdir(parents=True, exist_ok=True)
    for failed, filename in [(False, "dag.json"), (True, "failed.jsonl")]:
        out = folder / filename
        with out.with_suffix(".tmp").open("w", encoding="utf-8") as f:
            for (line,) in db.execute("""SELECT payload FROM results
                WHERE dataset=? AND bucket=? AND (status='failed')=?
                ORDER BY row_id, CASE tier WHEN 'easy' THEN 1 WHEN 'middle' THEN 2 ELSE 3 END""",
                                      (dataset, group, failed)):
                f.write(line + "\n")
        out.with_suffix(".tmp").replace(out)


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (root / "pid").write_text(str(os.getpid()))
    db = sqlite3.connect(root / "results.sqlite3")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS results(
        tag TEXT PRIMARY KEY, dataset TEXT, bucket TEXT, row_id INTEGER,
        tier TEXT, status TEXT, finished REAL, payload TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS groups_idx ON results(dataset,bucket,status)")
    db.commit()
    start = time.time()
    totals = {}
    for name in DATASETS:
        totals[name] = {}
        for group in GROUPS:
            src = args.base / DATASETS[name] / "dataset" / (group + "-triplets.jsonl")
            with src.open("rb") as f:
                count = sum(1 for line in f if line.strip())
            totals[name][group] = min(count, args.limit or count)*3
    def report(stage):
        snapshot = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stage=stage,
                        elapsed_seconds=round(time.time()-start), targets=totals)
        snapshot["counts"] = db.execute("""SELECT dataset,bucket,status,count(*)
            FROM results GROUP BY dataset,bucket,status""").fetchall()
        tmp = root / "progress.tmp"
        tmp.write_text(encode(snapshot))
        tmp.replace(root / "progress.json")
        print(encode(snapshot),flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in DATASETS:
            for group in GROUPS:
                stage = name + "/" + group
                report(stage)
                done = {tag for tag, status in db.execute(
                    "SELECT tag,status FROM results WHERE dataset=? AND bucket=?", (name, group))
                        if status != "failed" or not args.retry_failed}
                pending = {}
                def flush():
                    ready, _ = cf.wait(pending,return_when=cf.FIRST_COMPLETED)
                    for future in ready:
                        tag, number, tier = pending.pop(future)
                        status, line = future.result()
                        db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?,?,?)",
                                   (tag,name,group,number,tier,status,time.time(),line))
                        done.add(tag)
                        if status == "failed":
                            print("FAILED", tag, json.loads(line)["error"][:180],flush=True)
                    db.commit()
                    if len(done) < 20 or len(done) % 25 < len(ready):
                        report(stage)
                for i,item in enumerate(candidates(args.base,name,group)):
                    if i >= totals[name][group]:
                        break
                    if item["tag"] in done:
                        continue
                    pending[pool.submit(work,item)] = (item["tag"], item["row_id"], item["tier"])
                    if len(pending) >= args.workers * 2:
                        flush()
                while pending:
                    flush()
                if len(done) != totals[name][group]:
                    raise RuntimeError("Input tag count mismatch")
                export(db, root / name / group, name, group)
                report(stage + " exported")
    report("finished")
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Smoke test rows per group, use separate output")
    parser.add_argument("--retry-failed", action="store_true")
    run(parser.parse_args())
