from pathlib import Path
import requests, json, hashlib, time, os
from concurrent.futures import ThreadPoolExecutor

root = Path(os.getenv("MODEL_DIR", "/root/mid-2608-models"))
jobs = []
checks = []
for model in ("Qwen/Qwen2.5-Math-1.5B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Qwen/Qwen2.5-0.5B-Instruct"):
    name = model.split("/")[-1]
    if os.getenv("ONLY") and os.getenv("ONLY") not in name:
        continue
    folder = root/name
    folder.mkdir(parents=True,exist_ok=True)
    meta = Path(name+".json")
    if not meta.exists():
        response = requests.get(f"https://www.modelscope.cn/api/v1/models/{model}/repo/files?Revision=master&Recursive=true",timeout=30)
        response.raise_for_status()
        meta.write_bytes(response.content)
    for entry in json.loads(meta.read_text())["Data"]["Files"]:
        file = entry["Path"]
        if not (file.endswith((".json",".safetensors",".txt")) or file=="LICENSE"):
            continue
        target = folder/file
        size = entry["Size"]
        digest = entry["Sha256"]
        checks.append((target,digest))
        url = f"https://www.modelscope.cn/models/{model}/resolve/master/{file}"
        step=32*1024**2
        with target.open("ab") as handle:
            handle.truncate(size)
        for offset in range(0,size,step):
            jobs.append((target,url,offset,min(size,offset+step),size))

def download(job):
    target,url,start,stop,size=job
    marker = target.with_name(target.name+".done")
    if marker.exists() and str(start) in marker.read_text().splitlines():
        return
    for attempt in range(6):
        try:
            headers={"Range":f"bytes={start}-{stop-1}"} if stop-start<size else {}
            response=requests.get(url,headers=headers,timeout=65)
            response.raise_for_status()
            if headers:
                assert response.headers.get("Content-Range","").startswith(f"bytes {start}-{stop-1}/")
            assert len(response.content)==stop-start
            with target.open("r+b") as handle:
                handle.seek(start)
                handle.write(response.content)
            with marker.open("a") as handle:
                print(start,file=handle)
            print(target.parent.name,target.name,start,flush=True)
            return
        except Exception as error:
            print("retry",target.name,start,type(error).__name__,str(error)[:60],flush=True)
            time.sleep(attempt+1)
    raise RuntimeError(job)

with ThreadPoolExecutor(int(os.getenv("WORKERS", "10"))) as pool:
    list(pool.map(download,jobs))
for target,digest in checks:
    with target.open("rb") as handle:
        assert hashlib.file_digest(handle,"sha256").hexdigest()==digest, target
    print("verified",target,flush=True)
