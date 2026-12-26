import csv, sqlite3, time, json, os
from collections import Counter
from pathlib import Path
from report100 import inputs, count_edges
import gzip

def report():
    rows={row["row_id"]:row["uuid"] for row in inputs()}
    methods=["LCoT2Tree","Mapping the Minds","CoT2Graph","CoT2DAG"]
    lengths={rid:tokens for rid,tokens,*rest in json.loads(Path("sizes.json").read_text())[:100]}
    with sqlite3.connect("file:results.db?mode=ro",uri=True,timeout=30) as db:
        db.execute("BEGIN")
        times={(rid,method):(start,end) for rid,method,start,end in db.execute("select * from times")}
        graphs={(rid,method):(nodes,blob,error) for rid,method,nodes,blob,error in db.execute("select rid,method,n,graph,error from graphs")}
        calls=dict(db.execute("select stage,count(*) from calls group by stage"))
    common=set(rows)
    counts={}
    failures={}
    for method in methods:
        passed=set()
        for rid in rows:
            key=(rid,method)
            if key not in graphs:
                continue
            nodes,blob,error=graphs[key]
            if error:
                failures[key]=error
                continue
            graph=json.loads(gzip.decompress(blob))
            edges=count_edges(graph)
            counts[key]=(nodes,edges,2*nodes+edges+1)
            passed.add(rid)
        common &= passed
    finished=len(graphs)==400
    now=time.time()
    started=min([start for start,end in times.values()] or [now])
    elapsed=(max(end or now for start,end in times.values()) if finished else now)-started
    with Path('audit.tmp').open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.writer(out)
        writer.writerow(["row_id","uuid","tokens","method","status","wall_s","nodes","edges","est_requests","common","error"])
        for rid in rows:
            for method in methods:
                key=(rid,method)
                start,end=times.get(key,(None,None))
                status="success" if key in counts else "failed" if key in failures else "active" if start else "pending"
                writer.writerow([rid,rows[rid],lengths[rid],method,status,round((end or now)-start,2) if start else "",*counts.get(key,("","","")),int(rid in common),failures.get(key,"")])
    os.replace("audit.tmp","audit.csv")
    lines=["# OpenR1-Math-220k · 100 条完整推理", "",f"截至 {time.strftime('%F %T %Z')}，已结束 {len(graphs)}/400 个构图任务，累计 {elapsed/60:.1f} 分钟，四方法共同成功 {len(common)}/100。","","|方法|成功|失败|运行中|未开始|已结束任务成功率|节点|边|预计评分请求|相对该方法减少|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        good=sum(key[1]==method for key in counts)
        failed=sum(key[1]==method for key in failures)
        active=sum(key[1]==method and key not in graphs for key in times)
        done=good+failed
        rate=f"{good/done:.1%}" if done else "—"
        estimates=["—"]*4
        if common:
            means=[sum(col)/len(common) for col in zip(*(counts[rid,method] for rid in common))]
            reduction=1-sum(counts[rid,"CoT2DAG"][2] for rid in common)/len(common)/means[-1]
            estimates=[*(f"{value:.2f}" for value in means),f"{reduction:.2%}" if method!="CoT2DAG" else "—"]
        lines.append("|"+"|".join(map(str,[method,good,failed,active,100-active-done,rate,*estimates]))+"|")
    lines+=["","结构均值仅统计共同成功的题，预计评分请求按 2N+E+1 计算。单项耗时含排队和并发等待，不能相加。","",f"实际构图生成次数（含重试） {calls}","",f"失败分类 {dict(Counter((method,reason.split('(')[0]) for (_,method),reason in failures.items()))}"]
    Path('summary.tmp').write_text('\n'.join(lines)+'\n',encoding='utf8')
    os.replace('summary.tmp','summary.md')
    return finished

if __name__=="__main__":
    pid=int(Path("pilot.pid").read_text())
    while not report():
        process=Path(f"/proc/{pid}/cmdline")
        if not process.exists() or b'pilot.py' not in process.read_bytes():
            report()
            break
        time.sleep(60)
