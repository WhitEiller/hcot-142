import argparse
import concurrent.futures as futures
import fcntl
import gzip
import hashlib
import json
import os
import queue
import sqlite3
import threading
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from adapt import methods
from embedding import SentenceTransformerEmbedder
from report100 import inputs,summarize

model_path="models/Qwen3-4B-Instruct-2507"
guard=open("worker.lock","a")
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
options=argparse.ArgumentParser()
options.add_argument("--limit",type=int,default=100)
options.add_argument("--retry",action="store_true")
args=options.parse_args()
assert 0<args.limit<=100
torch.set_num_threads(3)
torch.manual_seed(42)
db=sqlite3.connect("results.db",check_same_thread=False,timeout=60,isolation_level=None)
db.executescript("""
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY,output BLOB,stage TEXT, rid INTEGER, ts REAL);
CREATE TABLE IF NOT EXISTS times(rid INTEGER,method TEXT,started REAL,ended REAL,PRIMARY KEY(rid,method));
CREATE TABLE IF NOT EXISTS graphs(rid INTEGER,tier TEXT,method TEXT,n INTEGER,graph BLOB,error TEXT,PRIMARY KEY(rid,tier,method));
CREATE TABLE IF NOT EXISTS version(fingerprint TEXT PRIMARY KEY);
""")
fingerprint=hashlib.sha256(Path("paths.jsonl.gz").read_bytes()+Path("methods.py").read_bytes()+Path("sources.json").read_bytes()+model_path.encode()+Path("adapt.py").read_bytes()+Path("build_dag.py").read_bytes()+Path("compact_dag.py").read_bytes()).hexdigest()
db.execute("INSERT OR IGNORE INTO version VALUES (?)",(fingerprint,))
if db.execute("SELECT count(*) FROM version").fetchone()[0]!=1:
    db.execute("DELETE FROM version WHERE fingerprint=?",(fingerprint,))
    raise RuntimeError("Input or adapter changed. Use a fresh results directory.")
lock=threading.Lock()
pending=queue.Queue()
tokenizer=AutoTokenizer.from_pretrained(model_path,padding_side="left",local_files_only=True)
llm=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True).eval()
embedder=SentenceTransformerEmbedder("models/all-mpnet-base-v2")
print("READY",fingerprint,flush=True)

@torch.inference_mode()
def generate(batch):
    try:
        inputs_gpu=tokenizer([item[0] for item in batch],padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        width=inputs_gpu["input_ids"].shape[1]
        temp=batch[0][1]
        limit=batch[0][2]
        if width+limit>32768 or width*len(batch)>30000 or (width+limit)*len(batch)>66000:
            if len(batch)==1:
                raise ValueError("input exceeds 32768 token context")
            middle=len(batch)//2
            generate(batch[:middle])
            generate(batch[middle:])
            return
        params=dict(do_sample=temp>0,temperature=temp or 1.,top_p=1.,top_k=0, max_new_tokens=limit,pad_token_id=tokenizer.pad_token_id,repetition_penalty=1.)
        ids=llm.generate(**inputs_gpu,**params)
        outputs=tokenizer.batch_decode(ids[:,width:],skip_special_tokens=True)
        for item,result in zip(batch,outputs):
            item[3].set_result(result.strip())
    except Exception as exc:
        if len(batch)>1:
            if isinstance(exc,torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            generate(batch[:len(batch)//2])
            generate(batch[len(batch)//2:])
        else:
            batch[0][3].set_exception(exc)

def serve():
    buckets={}
    while True:
        try:
            first=pending.get(timeout=.03 if buckets else None)
            if first is None:
                return
            key=(first[1],first[2],len(first[0])//5500)
            buckets.setdefault(key,[]).append(first)
            if len(buckets[key])<40 and not pending.empty():
                continue
        except queue.Empty:
            pass
        key=next(iter(buckets))
        batch=buckets.pop(key)
        if len(batch)>40:
            buckets[key]=batch[40:]
        generate(batch[:40])

def process(task):
    row,method=task
    with lock:
        db.execute("INSERT OR REPLACE INTO times VALUES(?,?,?,NULL)",(row["row_id"],method,time.time()))
    def ask(stage,prompt,parser,limit,temp=0.,index=0):
        feedback=""
        for trial in range(6):
            message=prompt+feedback
            text=tokenizer.apply_chat_template([{"role":"user","content":message}],tokenize=False,add_generation_prompt=True)
            temperature=(temp or (.15 if trial else 0.)) if trial<3 else .55
            key=hashlib.sha256(json.dumps([model_path,stage,text,limit,index,temperature,trial]).encode()).hexdigest()
            with lock:
                cached=db.execute("SELECT output FROM calls WHERE id=?",(key,)).fetchone()
            if cached:
                raw=gzip.decompress(cached[0]).decode()
            else:
                result=futures.Future()
                pending.put((text,temperature,limit,result))
                raw=result.result()
                with lock:
                    db.execute("INSERT OR IGNORE INTO calls VALUES (?,?,?,?,?)",(key,gzip.compress(raw.encode(),1),stage,row["row_id"],time.time()))
            try:
                return parser(raw)
            except (KeyError,ValueError,TypeError,IndexError,AttributeError) as exc:
                feedback="\nCorrect your output format. Use the required schema and all requested indices. Issue: "+str(exc)[:100]
        raise ValueError(stage+feedback)
    rid,tier=row["row_id"],row["tier"]
    try:
        result=methods[method](row,ask,embedder)
        count=len(result["nodes"])
        if not count:
            raise ValueError("empty reasoning graph")
        record=(rid,tier,method,count,gzip.compress(json.dumps(result,ensure_ascii=False).encode(),2),None)
    except Exception as exc:
        record=(rid,tier,method,None,None,repr(exc)[:400])
    with lock:
        db.execute("INSERT OR REPLACE INTO graphs VALUES (?,?,?,?,?,?)",record)
        db.execute("UPDATE times SET ended=? WHERE rid=? AND method=?",(time.time(),rid,method))
    return record[:4],record[-1]

def main():
    query="SELECT rid,tier,method FROM graphs"+(" WHERE n IS NOT NULL" if args.retry else "")
    done=set(db.execute(query))
    rows=list(inputs())[:args.limit]
    tasks=iter([(row,method) for row in rows for method in methods if (row["row_id"],row["tier"],method) not in done])
    server=threading.Thread(target=serve,daemon=True)
    server.start()
    started=time.time()
    with futures.ThreadPoolExecutor(16) as pool:
        todo=set()
        finished=0
        while True:
            while len(todo)<16:
                task=next(tasks,None)
                if task is None:
                    break
                todo.add(pool.submit(process,task))
            if not todo:
                break
            ready,todo=futures.wait(todo,return_when=futures.FIRST_COMPLETED)
            for job in ready:
                key,error=job.result()
                finished+=1
                if finished<=25 or error or finished%4==0:
                    print(time.strftime("%F %T"),finished,key,error or "",round(time.time()-started,2),flush=True)
                if finished%4==0:
                    summarize()
    pending.put(None)
    server.join()
    summarize()

if __name__=="__main__":
    main()
