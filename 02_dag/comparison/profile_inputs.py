import gzip,json,sys,statistics,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import yaml
from tokenizers import Tokenizer
sys.path.insert(0,'vendor/LLM-StructReasoning-EMNLP26')
from cot2graph.segmentation import build_marker_pattern,segment_cot
options=yaml.safe_load(Path("vendor/LLM-StructReasoning-EMNLP26/configs/default.yaml").read_text())['segmentation']
pattern=build_marker_pattern(options['markers'])
tokenizer=Tokenizer.from_file("models/Qwen3-4B-Instruct-2507/tokenizer.json")
def measure(line):
    row=json.loads(line)
    text=row['prediction']
    nodes=len(segment_cot(text,pattern,options['min_chars']))
    tokens=len(tokenizer.encode(text,add_special_tokens=False).ids)
    return row["row_id"],tokens,nodes,nodes*(nodes+1)//2
if __name__=="__main__":
    with gzip.open('paths.jsonl.gz') as lines, ProcessPoolExecutor(6) as pool:
        values=list(pool.map(measure,lines,chunksize=20))
    Path('sizes.json').write_text(json.dumps(values))
    for label,items in zip(['id','tokens','steps','max_pairs'],zip(*values)):
        print(label,'sum',sum(items),'mean',statistics.mean(items),'median',statistics.median(items),'max',max(items))
    print('first',values[:6])
    print('over 12000',sum(row[1]>12000 for row in values))
