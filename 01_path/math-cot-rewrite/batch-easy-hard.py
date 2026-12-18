import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import sqlite3
import time
import unicodedata
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "datasets/jasonrqh/Math-CoT-20k/Math-CoT-20k.parquet"
SOURCE_SHA = "3166f342ec838ebe0979be43923abb33fa1c80f33043aa6acc04e5d82161142a"
MODEL = "Qwen4-35B-A3B-Uncensored-Q4_K_M"
URL = "http://127.0.0.1:8000"
TIERS = ("easy", "hard")
RESPONSE_SCOPE = "row_id < ? AND tier IN (?, ?)"
SHORT_CONTEXT = 13000
LONG_CONTEXT = 24576
INITIAL_BUDGET = 2304
CONTEXT_MARGIN = 16
MAX_ATTEMPTS = 3
TAG = re.compile(r"^[ \t]*(?:[-*][ \t]+|\d+\.[ \t]+)?(?:\*\*)?(Derive|Explain|Check|Final|Review)(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*", re.I | re.M)
LATEX = LatexExtractionConfig(boxed_match_priority=0)
EXPR = ExprExtractionConfig()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def fetch(path, data=None, timeout=12):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
    req = Request(URL + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def generate(row, system, attempt, feedback, context_tokens):
    instructions = system
    if feedback:
        instructions += "\n\nOn this retry, correct the following issue: " + feedback
    messages = [{"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(row, ensure_ascii=False)}]
    template_options = {"enable_thinking": False}
    max_tokens = INITIAL_BUDGET
    try:
        if attempt > 1:
            template = fetch("/apply-template", {"messages": messages, "chat_template_kwargs": template_options})
            tokens = fetch("/tokenize", {"content": template["prompt"], "add_special": False, "parse_special": True})
            max_tokens = min(4096, context_tokens - len(tokens["tokens"]) - CONTEXT_MARGIN)
            if max_tokens < INITIAL_BUDGET:
                messages[0]["content"] = system
                max_tokens = INITIAL_BUDGET
        output = fetch("/v1/chat/completions", {
            "model": MODEL,
            "messages": messages,
            "chat_template_kwargs": template_options,
            "temperature": 0 if attempt == 1 else 0.2, "seed": 42 + attempt,
            "max_tokens": max_tokens, "stop": ["\nEND_SOLUTION"],
        }, timeout=900)
    except HTTPError as error:
        message = error.read(8192).decode("utf-8", errors="replace")
        if error.code in (408, 409, 429, 500, 502, 503, 504):
            raise OSError(f"HTTP {error.code}: {message[:350]}") from error
        return {"request_error": f"HTTP {error.code}: {message[:600]}"}
    if not output.get("choices"):
        raise OSError("No choices returned by API")
    choice = output["choices"][0]
    return {"raw": choice["message"].get("content") or "", "finish_reason": choice["finish_reason"],
            "usage": output.get("usage", {})}


def parse_solution(raw):
    raw = raw.strip().removeprefix("\ufeff")
    fence = chr(96) * 3
    if raw.startswith(fence) and raw.endswith(fence) and "\n" in raw:
        raw = raw.split("\n", 1)[1][:-len(fence)].strip()
    raw = re.sub(r"\n[ \t]*END_SOLUTION[ \t]*$", "", raw)
    tags = list(TAG.finditer(raw))
    if not tags:
        raise ValueError("Missing Derive/Explain/Check/Final tags")
    blocks = [(tag[1].lower(), raw[tag.end():tags[i+1].start() if i+1 < len(tags) else len(raw)].strip())
              for i, tag in enumerate(tags)]
    if len(blocks) == 1 and blocks[0][0] == "review":
        return {"status": "review", "issue": blocks[0][1] or "Teacher requested review"}
    if len(blocks) < 2 or blocks[-1][0] != "final" or not blocks[-1][1]:
        raise ValueError("Missing complete Final line")
    if any(k not in {"derive", "explain", "check"} or not v for k, v in blocks[:-1]):
        raise ValueError("Invalid tagged steps")
    return {"status": "ok", "steps": [{"type": k, "text": v} for k, v in blocks[:-1]],
            "final_answer": blocks[-1][1], "preamble": raw[:tags[0].start()].strip()}


def normalize_answer(value):
    value = unicodedata.normalize("NFKC", value).strip()
    value = value.replace("$", "").replace(r"\left", "").replace(r"\right", "")
    if value.startswith(r"\boxed{") and value.endswith("}"):
        value = value[7:-1]
    return re.sub(r"[\s\u200b]+", "", value).rstrip(".。")


def verify_answer(gold, actual):
    gold_norm, actual_norm = map(normalize_answer, (gold, actual))
    if gold_norm and gold_norm == actual_norm:
        return "exact"
    if not gold_norm or not actual_norm:
        return "unverified"
    if re.fullmatch(r"[A-E]", gold_norm):
        match = re.fullmatch(r"(?:option|choice|选项)?[\(\[]?([A-E])[\)\]]?", actual_norm, re.I)
        return "choice" if match and match[1].upper() == gold_norm else "unverified"
    if re.search(r"[a-zA-Z]{4,}", re.sub(r"\\[a-zA-Z]+", "", gold_norm)):
        return "unverified"

    def symbolic(text):
        return parse(r"\boxed{" + text + "}", extraction_config=[LATEX, EXPR],
                     fallback_mode="no_fallback", extraction_mode="first_match", parsing_timeout=2)

    try:
        expected, observed = symbolic(gold_norm), symbolic(actual_norm)
        if expected and observed and verify(expected, observed, timeout_seconds=2):
            return "symbolic"
    except Exception:
        pass
    return "unverified"


def assess(row, tier, result):
    if "request_error" in result:
        return "review", result["request_error"]
    if result.get("finish_reason") != "stop":
        return "retry", "Complete the worked solution and give the final answer before the end marker."
    try:
        structured = parse_solution(result["raw"])
    except ValueError as error:
        return "retry", f"{error}. Use the required format."
    result["response"] = structured
    if structured["status"] == "review":
        return "review", structured["issue"]
    match = verify_answer(row["gold_answer"], structured["final_answer"])
    result["answer_validation"] = match
    counts = Counter(step["type"] for step in structured["steps"])
    issues = []
    if match == "unverified":
        issues.append("Recheck the final answer against the reference. Use the answer form requested by the problem.")
    if structured["preamble"] or structured["steps"][0]["type"] != "derive":
        issues.append("Start immediately with a Derive: line.")
    if tier in ("easy", "middle") and (counts["explain"] or counts["check"]):
        issues.append("Use only Derive: lines and give essential justification inline.")
    if tier == "hard" and (counts["explain"] < 2 or counts["check"] < 1):
        issues.append("Include two distinct mathematical explanations and a concrete Check: step.")
    return ("retry", " ".join(issues)) if issues else ("accepted", "")


def source_rows():
    index = 0
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=96, columns=["question", "response", "answer"]):
        for row in batch.to_pylist():
            yield index, {"question": row["question"], "source_reasoning": row["response"], "gold_answer": row["answer"]}
            index += 1


def open_db():
    db = sqlite3.connect(ROOT / "rewrite.sqlite3", timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("""CREATE TABLE IF NOT EXISTS responses (
        row_id INTEGER NOT NULL, tier TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL,
        result TEXT NOT NULL, PRIMARY KEY(row_id, tier))""")
    db.commit()
    return db


def progress(db, row_limit, started, initial, phase, phase_expected, phase_remaining):
    counts = db.execute(
        f"SELECT tier, status, COUNT(*) FROM responses WHERE {RESPONSE_SCOPE} GROUP BY tier, status",
        (row_limit, *TIERS),
    ).fetchall()
    by_tier = {tier: {"accepted": 0, "review": 0} for tier in TIERS}
    for tier, status, count in counts:
        by_tier[tier][status] = count
    done = sum(count for _, _, count in counts)
    complete_rows, accepted_rows = db.execute(
        f"""SELECT COUNT(*), COALESCE(SUM(accepted = 2), 0) FROM (
            SELECT SUM(status = 'accepted') AS accepted FROM responses
            WHERE {RESPONSE_SCOPE} GROUP BY row_id HAVING COUNT(*) = 2
        )""",
        (row_limit, *TIERS),
    ).fetchone()
    report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "completed": done, "expected": row_limit * len(TIERS),
              "tiers": by_tier, "complete_pairs": complete_rows, "accepted_pairs": accepted_rows,
              "phase": phase, "phase_expected": phase_expected, "phase_remaining": phase_remaining,
              "per_hour_this_run": round(3600 * (done - initial) / max(1, time.monotonic() - started), 1)}
    write_json(ROOT / "progress.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def manifest(prompts, expected):
    path = ROOT / "manifest.json"
    configuration = {"dataset": "jasonrqh/Math-CoT-20k", "parquet_sha256": SOURCE_SHA,
                     "expected": expected, "tiers": list(TIERS), "model": MODEL,
                     "max_attempts": MAX_ATTEMPTS, "prompts": prompts}
    with SOURCE.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SOURCE_SHA:
            raise RuntimeError("Math-CoT-20k checksum mismatch")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if {**saved, "expected": expected, "tiers": list(TIERS)} != configuration:
            raise RuntimeError("Configuration differs from the existing run")
        if saved == configuration:
            return
    write_json(path, configuration)


def export(db, row_limit):
    folder = ROOT / "dataset"
    folder.mkdir(exist_ok=True)
    names = ("math-cot-easy-hard.jsonl", "verified-easy-hard.jsonl", "review-easy-hard.jsonl")
    handles = [(folder / (name + ".tmp")).open("w", encoding="utf-8") for name in names]
    saved = db.execute(
        f"SELECT row_id, tier, result FROM responses WHERE {RESPONSE_SCOPE} ORDER BY row_id, tier",
        (row_limit, *TIERS),
    )
    current = next(saved, None)
    counts = Counter()
    try:
        for index, row in islice(source_rows(), row_limit):
            found = {}
            while current is not None and current[0] == index:
                found[current[1]] = json.loads(current[2])
                current = next(saved, None)
            if set(found) != set(TIERS):
                raise RuntimeError(f"Missing a tier for row {index}")
            line = json.dumps({"row_id": index, **row, "rewrites": found}, ensure_ascii=False) + "\n"
            handles[0].write(line)
            counts[names[0]] += 1
            target = 1 if all(r["status"] == "accepted" for r in found.values()) else 2
            handles[target].write(line)
            counts[names[target]] += 1
    finally:
        for handle in handles:
            handle.close()
    for name in names:
        (folder / (name + ".tmp")).replace(folder / name)
    write_json(folder / "summary-easy-hard.json", {name: counts[name] for name in names})
    print(f"Exported: {dict(counts)}", flush=True)


def phase_targets(lengths_file, row_limit, phase):
    lengths = json.loads(lengths_file.read_text(encoding="utf-8"))[:row_limit]
    if [item[0] for item in lengths] != list(range(row_limit)):
        raise ValueError("Token counts must cover every selected source row in order")
    targets = set()
    for index, easy, hard in lengths:
        for tier, length in zip(TIERS, (easy, hard)):
            required = length + INITIAL_BUDGET + CONTEXT_MARGIN
            if required > LONG_CONTEXT:
                raise ValueError(f"Input and output exceed {LONG_CONTEXT} tokens for row {index} {tier}")
            if (required <= SHORT_CONTEXT) == (phase == "short"):
                targets.add((index, tier))
    return targets


def run(db, workers, row_limit, phase, lengths_file):
    prompts = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))
    total_rows = pq.ParquetFile(SOURCE).metadata.num_rows
    if total_rows != 20480:
        raise RuntimeError(f"Expected 20480 rows, received {total_rows}")
    if not 1 <= row_limit <= total_rows:
        raise ValueError(f"Row limit must be between 1 and {total_rows}")
    expected = row_limit * len(TIERS)
    manifest(prompts, expected)
    done = set(db.execute(f"SELECT row_id, tier FROM responses WHERE {RESPONSE_SCOPE}", (row_limit, *TIERS)))
    targets = phase_targets(lengths_file, row_limit, phase)
    remaining = targets - done
    context_tokens = SHORT_CONTEXT if phase == "short" else LONG_CONTEXT
    start, last_report = time.monotonic(), 0
    iterator = ((index, row, tier, 1, "", None) for index, row in islice(source_rows(), row_limit)
                for tier in TIERS if (index, tier) in remaining)
    pending = {}
    delayed = []
    failures = 0

    def schedule(pool, job):
        index, row, tier, attempt, feedback, previous = job
        system = prompts["common"] + "\n\n" + prompts["levels"][tier]
        pending[pool.submit(generate, row, system, attempt, feedback, context_tokens)] = job

    def next_job(pool):
        job = next(iterator, None)
        if job:
            schedule(pool, job)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(workers):
            next_job(pool)
        while pending or delayed:
            if pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED, timeout=3)
            else:
                time.sleep(1)
                completed = ()
            for future in completed:
                job = pending.pop(future)
                index, row, tier, attempt, feedback, previous = job
                try:
                    candidate = future.result()
                except (OSError, ValueError) as error:
                    failures += 1
                    print(f"API retry row {index} {tier}: {str(error)[:200]}", flush=True)
                    delayed.append((time.monotonic() + min(60, 4 + failures * 2), job))
                    continue
                failures = 0
                verdict, reason = assess(row, tier, candidate)
                best = previous
                if candidate.get("response", {}).get("status") == "ok":
                    if previous is None or candidate.get("answer_validation") != "unverified":
                        best = candidate
                if (verdict == "retry" or verdict == "review" and "request_error" not in candidate) and attempt < MAX_ATTEMPTS:
                    schedule(pool, (index, row, tier, attempt + 1, reason, best))
                    continue
                if verdict != "accepted" and best is not None and best is not candidate:
                    candidate["previous_candidate"] = best
                candidate.update(reason=reason, status="accepted" if verdict == "accepted" else "review", attempts=attempt)
                db.execute("INSERT INTO responses VALUES (?, ?, ?, ?, ?)",
                           (index, tier, candidate["status"], attempt, json.dumps(candidate, ensure_ascii=False)))
                db.commit()
                remaining.remove((index, tier))
                next_job(pool)
            now = time.monotonic()
            ready = [job for when, job in delayed if when <= now]
            delayed = [(when, job) for when, job in delayed if when > now]
            for job in ready:
                schedule(pool, job)
            if now - last_report >= 30:
                progress(db, row_limit, start, len(done), phase, len(targets), len(remaining))
                last_report = now
    progress(db, row_limit, start, len(done), phase, len(targets), len(remaining))
    if remaining:
        raise RuntimeError("The current phase has unfinished responses")
    if phase == "long":
        count = db.execute(
            f"SELECT COUNT(*) FROM responses WHERE {RESPONSE_SCOPE}", (row_limit, *TIERS),
        ).fetchone()[0]
        if count != expected:
            raise RuntimeError("Response count differs from the manifest")
        export(db, row_limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--row-limit", type=int, default=10000)
    parser.add_argument("--phase", choices=("short", "long"), required=True)
    parser.add_argument("--prompt-lengths", type=Path, default=ROOT / "measurements/math-cot-prompt-lengths.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    with closing(open_db()) as db:
        run(db, args.workers, args.row_limit, args.phase, args.prompt_lengths)
