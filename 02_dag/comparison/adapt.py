import json, re, importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import methods as base
from build_dag import (induce_reasoning_dag,validate_dependencies,validate_answer_support,GRAPH_INDUCTION_PROMPT)
from compact_dag import compact
spec = importlib.util.spec_from_file_location("dag_split", Path("split_thought.py"))
splitter=importlib.util.module_from_spec(spec)
spec.loader.exec_module(splitter)
original_edit=base.edges.edit_distance
threshold=base.config["edges"]["dedup_edit_distance"]
def bounded_edit(left,right):
    if abs(len(left)-len(right))>=threshold:
        return threshold
    return original_edit(left,right)
base.edges.edit_distance=bounded_edit

def dag(row,ask,embed):
    parts=splitter.split_text(row['prediction'],splitter.split_words)
    source={f"s{idx}":part for idx,part in enumerate(parts,1)}
    item=dict(question=row['question'],answer=row['answer'],thoughts_list=source)
    unit_text={}
    def completion(prompt):
        if prompt.startswith("Given a mathematical problem and a sequence"):
            query=prompt.split("Return only JSON:")[0].replace("Write a concise self-contained text for each semantic node.","The node text will be copied from its original fragments automatically.")
            query+='\nReturn only JSON. Use one array per semantic node in order: [last fragment number, [direct parent node numbers]]. Node numbers are implicit and start at 1. Example for four fragments: {"nodes":[[2,[]],[3,[]],[4,[1,2]]]}. Do not output the text. Final fragment number must be '+str(len(parts))+'.'
            def parse(raw):
                nodes,parents=[],{}
                start=1
                for idx,(last,deps) in enumerate(base.as_json(raw)['nodes'],1):
                    last=int(str(last).lstrip('s'))
                    base.check(start<=last<=len(parts),'Invalid fragment endpoint, require strictly increasing numbers.')
                    key=f"v{idx}"
                    nodes.append(dict(id=key,source_ids=[f"s{n}" for n in range(start,last+1)],text='\n\n'.join(parts[start-1:last])))
                    parents[key]=["v"+str(parent).lstrip("v") for parent in deps]
                    start=last+1
                base.check(start==len(parts)+1,'Must cover every fragment up to '+str(len(parts)))
                units={node['id']:node['text'] for node in nodes}
                validate_dependencies(parents,units)
                unit_text.update(units)
                return dict(semantic_nodes=nodes,dependencies=parents)
            data=ask('dag',query,parse,4096)
        elif 'answer_support_nodes' in prompt or 'route_endpoints' in prompt:
            def parse(raw):
                result=base.as_json(raw)
                validate_answer_support(result,unit_text)
                return result
            data=ask('support',prompt,parse,1024)
        else:
            data=ask('proof',prompt,base.as_json,512)
        return json.dumps(data,ensure_ascii=False),dict(prompt_tokens=0,completion_tokens=0)
    full=induce_reasoning_dag(item,completion)
    result=compact(full,set(),mode='refined')
    steps={node['id']:node for node in result['nodes'] if node['type']=='step'}
    links=[[edge['source'],edge['target']] for edge in result['edges'] if edge['source'] in steps and edge['target'] in steps]
    return dict(nodes=steps,edges=links,dag=result)

pair_pool=ThreadPoolExecutor(64)
def graph_pairs(row,ask,embed):
    steps=base.segmentation.segment_cot(row["prediction"],base.markers,base.config["segmentation"]["min_chars"])
    options=base.config["edges"]
    entry={"cot":{"parsed":steps},"problem":row["question"],"answer":""}
    nodes,pairs,prompts,reps=base.edges.build_pairs(entry,base.edge_prompt,options["dedup_edit_distance"])
    matrix={name:{} for name in nodes}
    def parse(raw):
        response=base.as_json(raw)
        base.check(response["class"] in base.edges.EDGE_CLASSES and 0<=int(response["strength"])<=10,"unknown edge")
        return {"class":response["class"],"strength":int(response["strength"])}
    def evaluate(pair):
        (src,dst),query=pair
        if dst!="solution":
            matrix[src][dst]=ask("pair",query,parse,48)
    tasks=list(zip(pairs,prompts))
    for offset in range(0,len(tasks),64):
        list(pair_pool.map(evaluate,tasks[offset:offset+64]))
    filtered=base.graph.prune_matrix(matrix,options["min_strength"])
    compressed=base.graph.compress_graph({"matrix":filtered,"representative":reps},options["tie_break"])
    buckets={name:[] for name in compressed["matrix"] if name.isdigit()}
    for name,value in steps.items():
        target=compressed["representative"].get(name,name)
        if target in buckets:
            buckets[target].append(value)
    return dict(nodes=buckets,edges=compressed["matrix"],representative=compressed["representative"])

methods={"CoT2Graph":graph_pairs,"CoT2DAG":dag,"LCoT2Tree":base.tree,"Mapping the Minds":base.minds}
