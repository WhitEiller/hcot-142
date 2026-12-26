import csv, gzip, json, sqlite3, statistics, time
from pathlib import Path
from itertools import islice
def inputs():
    with gzip.open("paths.jsonl.gz") as data:
        for line in islice(data,100):
            yield json.loads(line)
def count_edges(graph):
    ids=set(graph['nodes'])
    links=graph['edges']
    if isinstance(links,dict):
        pairs=((source,target) for source,links_to in links.items() for target in links_to)
    else:
        pairs=((link[0],link[1]) for link in links)
    return len({(src,dst) for src,dst in pairs if src in ids and dst in ids and src!=dst})
def summarize():
    db=sqlite3.connect("file:results.db?mode=ro",uri=True,timeout=60)
    methods=['LCoT2Tree','Mapping the Minds','CoT2Graph','CoT2DAG']
    ids={row['row_id']:row['uuid'] for row in inputs()}
    assert len(ids)==len(set(ids.values()))==100
    db.execute("BEGIN")
    results={key:{} for key in methods}
    times={(rid,method):(start,end) for rid,method,start,end in db.execute("SELECT * FROM times")}
    errors={key:[] for key in methods}
    for rid,method,n,blob,error in db.execute("SELECT rid,method,n,graph,error FROM graphs"):
        if error:
            errors[method].append((rid,error))
            continue
        data=json.loads(gzip.decompress(blob))
        assert len(data['nodes'])==n and rid in ids
        edge_count=count_edges(data)
        results[method][rid]=(n,edge_count,2*n+edge_count+1)
    common=sorted(set.intersection(*[set(rows) for rows in results.values()]))
    calls=dict(db.execute('SELECT stage,count(*) FROM calls GROUP BY stage'))
    db.close()
    completed=sum(end is not None for start,end in times.values())
    end_time=max(end for start,end in times.values()) if completed==400 else time.time()
    elapsed=round(end_time-min([value[0] for value in times.values()] or [end_time]),2)
    status=dict(total=100,finished=completed,wall_seconds=elapsed,matched=len(common),calls=calls,methods={},errors=errors)
    for method,rows in results.items():
        durations=[end-start for (_,key),(start,end) in times.items() if key==method and end]
        stats=dict(success=len(rows),failed=len(errors[method]),attempted=len(durations),mean_task_seconds=round(statistics.mean(durations),2) if durations else None)
        if common:
            n,e,requests=[statistics.mean(col) for col in zip(*(rows[rid] for rid in common))]
            stats.update(nodes=n,edges=e,est_requests=requests,reduction_pct=100*(1-statistics.mean(results['CoT2DAG'][rid][2] for rid in common)/requests))
        status['methods'][method]=stats
    path=Path("progress.json")
    path.with_suffix(".tmp").write_text(json.dumps(status,indent=2))
    path.with_suffix(".tmp").replace(path)
    with open('counts.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['rid','uuid','method','nodes','edges','est_requests','matched'])
        for method,rows in results.items():
            for rid,counts in sorted(rows.items()):
                writer.writerow([rid,ids[rid],method,*counts,int(rid in common)])
    print(json.dumps({key:value for key,value in status.items() if key!='errors'}),flush=True)
if __name__=='__main__':
    summarize()
