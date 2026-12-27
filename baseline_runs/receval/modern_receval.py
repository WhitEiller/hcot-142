#!/usr/bin/env python3
"""Historical diagnostic only. See ../README.md for parsing and metric limitations."""
import argparse, json, math, os, re, random
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from scipy.stats import somersd

STOP = re.compile(r"\s*(?:,\s*so\s+|\.|;\s*)")

def split_steps(text):
    chunks = [x.strip(" .") for x in re.split(r"\s*\[INFER\]\s*", text) if x.strip()]
    steps=[]
    for chunk in chunks:
        if "[BECAUSE]" in chunk:
            premise, conclusion = chunk.split("[BECAUSE]", 1)
        else:
            premise, conclusion = "", chunk
        conclusion = re.split(r"\s*\[AND\]\s*", conclusion, maxsplit=1)[-1]
        conclusion = conclusion.strip(" .")
        premise = premise.replace("[AND]", " and ").strip(" .")
        if conclusion:
            steps.append((premise, conclusion))
    return steps

def clauses(text):
    return [part.strip(" .") for part in re.split(r"\s+and\s+|\s*,\s*", text) if len(part.strip()) > 2]

class Evaluator:
    def __init__(self, nli_name, lm_name, device):
        self.device=torch.device(device)
        self.nli_tok=AutoTokenizer.from_pretrained(nli_name)
        self.nli=AutoModelForSequenceClassification.from_pretrained(nli_name).to(self.device).eval()
        self.lm_tok=AutoTokenizer.from_pretrained(lm_name)
        self.lm=AutoModelForCausalLM.from_pretrained(lm_name, torch_dtype=torch.bfloat16 if self.device.type=="cuda" else torch.float32).to(self.device).eval()
        self.lm_tok.pad_token=self.lm_tok.eos_token
        self.nli_labels=[str(x).lower() for x in self.nli.config.id2label.values()]

    @torch.inference_mode()
    def entail(self, premise, hypothesis):
        batch=self.nli_tok(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        prob=torch.softmax(self.nli(**batch).logits[0],-1)
        index=next((i for i,x in enumerate(self.nli_labels) if "entail" in x), int(prob.argmax()))
        return float(prob[index])

    @torch.inference_mode()
    def logprob(self, context, target):
        left=(context+" ").strip()+" " if context.strip() else ""
        ids=self.lm_tok(left+target, return_tensors="pt", truncation=True, max_length=512).input_ids.to(self.device)
        target_ids=self.lm_tok(target, add_special_tokens=False).input_ids
        logits=self.lm(ids).logits[0,:-1]
        labels=ids[0,1:]
        start=max(0, labels.numel()-len(target_ids))
        return float(torch.log_softmax(logits[start:],-1).gather(1,labels[start:,None]).mean())

    def score_chain(self, context, answer, chain):
        steps=split_steps(chain)
        if not steps:
            return {"intra":0.,"inter":0.,"info":0.,"steps":0}
        prior=[]; intra=[]; inter=[]; info=[]
        for premise, conclusion in steps:
            p_units=clauses(premise)
            p=" and ".join(prior[-8:]+p_units) or context
            intra.append(self.entail(p, conclusion))
            inter.append(self.entail(context+" "+" ".join(prior[-8:]), conclusion))
            prev=" ".join(prior)
            info.append(self.logprob(prev, conclusion)-self.logprob("", conclusion))
            prior.append(conclusion)
        return {"intra":min(intra),"inter":min(inter),"info":min(info),"steps":len(steps)}

def negate(chain):
    steps=split_steps(chain)
    if not steps: return chain
    premise, conclusion=steps[-1]
    if re.search(r"\bnot\b", conclusion, re.I):
        conclusion=re.sub(r"\bnot\s+", "", conclusion, count=1, flags=re.I)
    else: conclusion="not "+conclusion
    rendered=[]
    for p,c in steps[:-1]: rendered.append("[BECAUSE] "+p+" [INFER] "+c)
    rendered.append("[BECAUSE] "+premise+" [INFER] "+conclusion)
    return " ".join(rendered)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="task2_test.jsonl")
    ap.add_argument("--output",default="receval-modern.json")
    ap.add_argument("--limit",type=int,default=100)
    ap.add_argument("--nli",default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    ap.add_argument("--lm",default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=ap.parse_args(); ev=Evaluator(args.nli,args.lm,args.device)
    rows=[json.loads(line) for line in open(args.data,encoding="utf-8")][:args.limit]
    gold=[]; bad=[]
    for row in rows:
        context=row.get("context",""); chain=row.get("full_text_proof","")
        gold.append(ev.score_chain(context,row.get("answer",""),chain))
        bad.append(ev.score_chain(context,row.get("answer",""),negate(chain)))
        if len(gold)%10==0: print("scored",len(gold),flush=True)
    result={"config":vars(args),"n":len(rows),"gold":gold,"negated":bad}
    for key in ("intra","inter","info"):
        result[key+"_somers_d"]=float(somersd([1]*len(gold)+[0]*len(bad),[x[key] for x in gold]+[x[key] for x in bad]).statistic)
    Path(args.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:result[k] for k in result if k.endswith("somers_d")},indent=2))
if __name__=="__main__": main()
