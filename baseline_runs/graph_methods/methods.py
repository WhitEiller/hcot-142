import ast
import json
import re
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
vendor = BASE / "vendor"
lc = vendor / "LCoT2Tree/src/cot2tree"
cg = vendor / "LLM-StructReasoning-EMNLP26"
sys.path[:0] = list(map(str, [lc, cg, vendor/"LLM-MindMap"]))
from split_thought import split_text, split_words
from build_tree import generate_tree
from cot2graph import edges, graph, segmentation
from pipeline import MindMapPipeline
from clustering import parse_cluster_json
from semantics import parse_semantics_payload
from llm import _build_cluster_prompt, _build_semantic_prompt

def prompt(file):
    tree = ast.parse((lc/file).read_text())
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and getattr(node.targets[0],"id",None)=="prompt")

sketch_prompt = prompt("extract_sketch.py")
assign_prompt = prompt("assign_step.py")
config = yaml.safe_load((cg/"configs/default.yaml").read_text())
markers = segmentation.build_marker_pattern(config["segmentation"]["markers"])
edge_prompt = (cg/config["edges"]["prompt"]).read_text()

def check(condition, message):
    if not condition:
        raise ValueError(message)

def as_json(raw):
    data = raw[raw.index("{"):raw.rindex("}")+1]
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return json.loads(re.sub(r'\\(?!["\\/bfnrtu])',r'\\\\',data),strict=False)

def tree(row, ask, embed):
    text = row["prediction"].split("<think>")[-1].split("</think>")[0]
    parts = split_text(text,split_words)
    def parse(raw):
        sketch = {int(num):body.strip() for num,body in re.findall(r"Step (\d+)[.:]\s*(.*?)(?=Step \d+[.:]|</reasoning_process>|$)",raw,re.S)}
        check(sketch and min(sketch)==1,"missing numbered sketch")
        return sketch
    sketch = ask("sketch",sketch_prompt.format(text=text),parse,1536)
    assignments = {}
    block = {}
    for index,part in enumerate(parts):
        block[index] = part
        if len(json.dumps(block,ensure_ascii=False).split(" ")) <= 600 and index+1<len(parts):
            continue
        def match(raw):
            result = {}
            for key, values in as_json(raw).items():
                number = int(key.lstrip("Bb"))
                check(isinstance(values,list),"expected a list of matches")
                levels = [int(str(val).lstrip("Aa")) for val in values]
                check(all(level in sketch for level in levels),"invalid step ID")
                result[number] = levels
            check(set(result)==set(block) and (assignments or any(result.values())),"unmatched thoughts")
            return result
        query = assign_prompt.format(reasoning_step=json.dumps(sketch,ensure_ascii=False),thoughts=json.dumps(block,ensure_ascii=False))
        query += "\nList B keys must be exactly " + json.dumps(["B"+str(num) for num in block]) + ". Each full text value is ONE thought even when it contains paragraphs. No extra keys."
        assignments.update(ask("matching",query,match,512))
        block = {}
    root = generate_tree({"assigned_step":{str(key):list(map(str,values)) for key,values in assignments.items()}})
    stack = [root]
    nodes, links = {}, []
    while stack:
        current = stack.pop()
        for child in current.children:
            nodes[child.value] = {"step":child.level,"thought":child.thought_list[0],"text":sketch[child.level]}
            links.append([current.value,child.value])
            stack.append(child)
    return dict(nodes=nodes,edges=links,virtual_root="0",thoughts=parts)

def minds(row, ask, embed):
    def cluster(units,temp,index):
        query = _build_cluster_prompt(units,temp,index)
        query = query.replace('  "content": merged text of the grouped units,\n','')
        query += "\nOutput only short titles without math and unit_indices. Omit content. It is restored from the original units. Example schema: {\"s0\":{\"title\":\"Setup\",\"unit_indices\":[0,1]}}."
        def parse(raw):
            try:
                payload = as_json(raw)
            except ValueError:
                blocks = re.findall(r'"(s\d+)"\s*:\s*(\{[^{}]*\})', raw)
                check(blocks and len(blocks)==raw.count("unit_indices"),"malformed cluster JSON")
                payload = {key:as_json(block) for key,block in blocks}
            steps = parse_cluster_json(json.dumps(payload))
            expected = list(range(len(units)))
            check([num for step in steps for num in step.unit_indices]==expected,f"Concatenated unit_indices must equal {expected}. No duplicates, no omissions.")
            for step in steps:
                check(step.unit_indices,"empty cluster")
                payload[step.key]["content"] = "\n\n".join(units[num].text for num in step.unit_indices)
            return json.dumps(payload)
        return ask("cluster",query,parse,1024,temp,index)
    def semantic(steps,temp,index):
        if len(steps)==1:
            return "{}"
        query = _build_semantic_prompt(steps,temp,index)
        def parse(raw):
            result = json.dumps(as_json(raw))
            pairs = parse_semantics_payload(result)
            want = {(first.key,second.key) for pos,first in enumerate(steps) for second in steps[pos+1:]}
            check(set(pairs)==want,"incomplete pair labels")
            return result
        return ask("semantics",query,parse,3072,temp,index)
    pipeline = MindMapPipeline(embedder=embed,cluster_llm=cluster,semantic_llm=semantic)
    result = pipeline.run(row["prediction"]).graph
    return dict(nodes={step.key:vars_step(step) for step in result.steps},
                edges=[[src,dst,label.value] for (src,dst),label in result.adjacency.items() if label.value!="independent"])

def vars_step(step):
    return dict(title=step.title,text=step.content,units=step.unit_indices)

def cotgraph(row, ask, embed):
    steps = segmentation.segment_cot(row["prediction"],markers,config["segmentation"]["min_chars"])
    options = config["edges"]
    entry = {"cot":{"parsed":steps},"problem":row["question"],"answer":""}
    nodes,pairs,prompts,representatives = edges.build_pairs(entry,edge_prompt,options["dedup_edit_distance"])
    matrix = {name:{} for name in nodes}
    def parse(raw):
        response = as_json(raw)
        check(response["class"] in edges.EDGE_CLASSES and 0<=int(response["strength"])<=10,"unknown edge")
        return {"class":response["class"],"strength":int(response["strength"])}
    for (src,dst),query in zip(pairs,prompts):
        if dst!="solution":
            matrix[src][dst] = ask("pair",query,parse,48)
    filtered = graph.prune_matrix(matrix,options["min_strength"])
    compressed = graph.compress_graph({"matrix":filtered,"representative":representatives},options["tie_break"])
    buckets = {name:[] for name in compressed["matrix"] if name.isdigit()}
    for name,value in steps.items():
        target = compressed["representative"].get(name,name)
        if target in buckets:
            buckets[target].append(value)
    return dict(nodes=buckets,edges=compressed["matrix"],representative=compressed["representative"])


methods = {"LCoT2Tree":tree, "Mapping the Minds":minds, "CoT2Graph":cotgraph}
