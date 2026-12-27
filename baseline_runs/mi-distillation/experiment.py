import os, sys, json, random, gc, time, hashlib
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

sys.path[:0]=["vendor","official/src"]
import seqlss_selection as mi
from interpolate_models import linear_interpolate
from data_processing.answer_extraction import extract_boxed_answers

root=Path(os.getenv("MODEL_DIR","/root/mid-2608-models"))
out=Path(os.getenv("RESULTS","results"))
out.mkdir(exist_ok=True,parents=True)
reason=root/"DeepSeek-R1-Distill-Qwen-1.5B"
instruct=root/"Qwen2.5-Math-1.5B-Instruct"
student=root/"Qwen2.5-0.5B-Instruct"
seed=42
grid=[0.,0.2,0.4,0.6,0.8,1.]
instruction=mi.EVAL_INSTRUCTION
torch.set_num_threads(6)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.43)

def save(name,data):
    target=out/(name+".json")
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False))
    tmp.replace(target)

def read(name):
    return json.loads((out/(name+".json")).read_text())

def prepare():
    import pyarrow.parquet as parquet
    source=parquet.read_table("train.parquet").to_pylist()
    test=[json.loads(line) for line in open("test.jsonl")]
    assert len(source)==7500 and len(test)==500
    clean=lambda value: "".join(value.split()).casefold()
    seen={clean(row["problem"]) for row in test}
    eligible=[]
    full=[]
    for index,row in enumerate(source):
        key=clean(row["problem"])
        boxed=extract_boxed_answers(row["solution"])
        if key in seen or not boxed or not boxed[-1].strip():
            continue
        seen.add(key)
        sample=dict(unique_id=index,problem=row["problem"],answer=boxed[-1],level=row["level"],type=row["type"])
        full.append(sample)
        if str(row["level"]).split()[-1] in ["1","2"]:
            eligible.append(sample)
    import pyarrow
    parquet.write_table(pyarrow.Table.from_pylist(full),"math_clean.parquet")
    train=random.Random(seed).sample(eligible,48)
    heldout=test
    assert len({row["unique_id"] for row in heldout})==500
    assert not {clean(row["problem"]) for row in train}.intersection(clean(row["problem"]) for row in test)
    save("train",train)
    save("test",[{key:row[key] for key in ("unique_id","problem","answer","level","subject")} for row in heldout])
    save("data",dict(raw=len(source),clean=len(full),eligible=len(eligible),train=len(train),test=len(heldout),overlap=0,
        sha256={file:hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in ["train.parquet","test.jsonl"]}))
    print(read("data"))

def load(folder,device="cpu",dtype=torch.bfloat16):
    return AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,dtype=dtype,attn_implementation="sdpa").to(device).eval()

def tokenizer(folder):
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    return tok

@torch.inference_mode()
def generate(model,tok,records,tag,limit,batch_size=16):
    start=time.time()
    results=[]
    model.eval()
    stops=sorted(set([tok.eos_token_id,151643,151645]))
    for offset in range(0,len(records),batch_size):
        batch=records[offset:offset+batch_size]
        set_seed(seed+offset)
        prompts=[mi.build_prompt(tok,item["problem"],instruction) for item in batch]
        inputs=tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        generated=model.generate(**inputs,max_new_tokens=limit,do_sample=True,temperature=0.6,top_p=0.95,
            top_k=0,repetition_penalty=1.,pad_token_id=tok.pad_token_id,eos_token_id=stops,use_cache=True)
        for item,ids in zip(batch,generated[:,inputs.input_ids.size(1):].tolist()):
            end=next((pos for pos,value in enumerate(ids) if value in stops),len(ids))
            text=tok.decode(ids[:end],skip_special_tokens=True).strip()
            correct=bool(text) and mi.is_correct_sample(item["problem"],text,item["answer"])
            results.append(dict(**item,cot_response=text,correct=correct,tokens=end,truncated=end==len(ids)))
        print(tag,len(results),sum(row["correct"] for row in results),"correct",round(time.time()-start,1),"s",flush=True)
    return results

def teacher(lam):
    name=f"teacher_{lam:.1f}"
    if (out/(name+".json")).exists():
        return
    tok=tokenizer(reason if lam==0 else instruct)
    model=load(instruct if lam==1 else reason)
    if 0<lam<1:
        other=load(instruct)
        assert set(model.state_dict())==set(other.state_dict())
        linear_interpolate(model,other,lam)
        del other
        gc.collect()
    from math500 import run
    rows=run(model.to("cuda"),tok,read("train"),seed,name,512)
    save(name,[dict(row,lam=lam,lss_group_key=row["unique_id"]) for row in rows])

def evaluate(folder,tag):
    from math500 import evaluate_all
    evaluate_all(folder,tag)

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="prepare":
        prepare()
    elif mode=="baseline":
        evaluate(student,"baseline")
    elif mode=="teacher":
        for lam in map(float,sys.argv[2:]):
            teacher(lam)
            gc.collect()
            torch.cuda.empty_cache()
    else:
        raise ValueError(mode)
