import gzip, json, hashlib, re
from pathlib import Path
from collections import Counter
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

repo = 'open-r1/OpenR1-Math-220k'
revision = 'e4e141ec9dea9f8326f4d347be56105859b2bd68'
seen, problems, lengths, shards = set(), set(), [], {}
skipped = Counter()
with gzip.GzipFile('paths.jsonl.gz','wb',compresslevel=4,mtime=0) as out:
    for shard in range(10):
        name = f'data/train-{shard:05d}-of-00010.parquet'
        path = Path(hf_hub_download(repo,name,repo_type='dataset',revision=revision))
        shards[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        offset = -1
        for batch in pq.ParquetFile(path).iter_batches(128):
            for row in batch.to_pylist():
                offset += 1
                key = row['uuid']
                question = (row['problem'] or '').strip()
                answer = (row['answer'] or '').strip()
                if not key or not answer or not question or key in seen or question in problems:
                    skipped['missing_or_duplicate'] += 1
                    continue
                for index, (full, complete, correct) in enumerate(zip(row['generations'],row['is_reasoning_complete'],row['correctness_math_verify'])):
                    think = re.search(r'<think>(.*?)</think>',full or '',re.S)
                    if complete and correct and think and think[1].strip():
                        prediction = think[1].strip()
                        break
                else:
                    skipped['no_complete_math_verify_pass'] += 1
                    continue
                record = dict(row_id=len(seen), uuid=key, tier='original', question=question, answer=answer, prediction=prediction, source=name, offset=offset, generation_index=index)
                out.write((json.dumps(record,ensure_ascii=False)+'\n').encode())
                seen.add(key)
                problems.add(question)
                lengths.append(len(prediction))
                if len(seen)==10000: break
            if len(seen)==10000: break
        if len(seen)==10000: break
assert len(problems)==len(seen)==10000
summary = dict(repo=repo,revision=revision,config="default",split="train",n=len(seen),shards=shards,skipped=skipped,mean_chars=sum(lengths)/len(lengths),chars_p50_p90_p99_max=[sorted(lengths)[i] for i in [4999,8999,9899,-1]],sha256=hashlib.sha256(Path('paths.jsonl.gz').read_bytes()).hexdigest())
Path('sample.json').write_text(json.dumps(summary,indent=2))
print(summary)
