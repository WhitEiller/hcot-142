import math, statistics
from collections import Counter, defaultdict
from experiment import (mi, out, student, seed, grid, load, tokenizer, instruction,
                        read, save, evaluate, gc, torch, set_seed, random, sys)

def select():
    scored=[]
    groups=defaultdict(list)
    model=load(student,"cuda")
    tok=tokenizer(student)
    for lam in grid:
        data=read(f"teacher_{lam:.1f}")
        assert len(data)==len(read("train"))
        for row in data:
            if not row["correct"] or row["truncated"]:
                continue
            metrics=mi.score_candidate_seq_lss(torch,model,tok,row,"cuda",instruction,4.)
            assert 0<=metrics["lss_score"]<=1
            candidate=dict(**row,**metrics)
            scored.append(candidate)
            groups[row["unique_id"]].append(candidate)
        print("lambda",lam,"pool",len(scored),"eligible questions",len(groups))
    assert groups
    save("scores",scored)
    best=mi.select_best_per_problem(scored)
    rng=random.Random(seed)
    control=[rng.choice(groups[row["unique_id"]]) for row in best]
    for name,rows in [("mi",best),("random",control)]:
        save("selected_"+name,rows)
        print(name,len(rows),Counter(row["lam"] for row in rows))
    assert [row["unique_id"] for row in best]==[row["unique_id"] for row in control]
    assert all(row["lss_score"]==max(item["lss_score"] for item in groups[row["unique_id"]]) for row in best)

def train(tag):
    set_seed(seed)
    rows=read("selected_"+tag)
    tok=tokenizer(student)
    model=load(student,"cuda",torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.config.use_cache=False
    model.train()
    params=list(model.parameters())
    masters=[torch.nn.Parameter(param.detach().cpu()) for param in params]
    optim=torch.optim.AdamW(masters,lr=1e-5,weight_decay=0.,foreach=False)
    rng=random.Random(seed)
    history=[]
    steps=3*math.ceil(len(rows)/32)
    for epoch in range(3):
        order=list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0,len(order),32):
            batch=order[start:start+32]
            model.zero_grad(set_to_none=True)
            losses=[]
            for index in batch:
                item=rows[index]
                prompt=mi.tokenize(tok,mi.build_prompt(tok,item["problem"],instruction))
                response=mi.tokenize(tok,item["cot_response"])+[tok.eos_token_id]
                ids=torch.tensor([prompt+response],device="cuda")
                labels=ids.clone()
                labels[:,:len(prompt)]=-100
                with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                    loss=model(input_ids=ids,labels=labels,use_cache=False).loss
                (loss/len(batch)).backward()
                losses.append(loss.detach().item())
                del ids,labels,loss
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            for param,master in zip(params,masters):
                master.grad=param.grad.detach().cpu()
                param.grad=None
            step=len(history)+1
            lr=1e-5*(1+math.cos(math.pi*(step-1)/steps))/2
            optim.param_groups[0]["lr"]=lr
            optim.step()
            optim.zero_grad(set_to_none=True)
            with torch.no_grad():
                for param,master in zip(params,masters):
                    param.copy_(master)
            history.append(dict(step=step,epoch=epoch+1,lr=lr,examples=len(batch),
                                loss=statistics.mean(losses),grad_norm=norm.item(),
                                peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1)))
            print(tag,history[-1],flush=True)
            save("training_"+tag,history)
    model.config.use_cache=True
    folder=out/("checkpoint_"+tag)
    model.to("cpu",dtype=torch.bfloat16).save_pretrained(folder)
    tok.save_pretrained(folder)

def summarize():
    summary={}
    for tag in ["baseline","random","mi"]:
        test=read("test")
        runs=[read(f"{tag}_run{repeat}") for repeat in range(1,5)]
        assert all([item["unique_id"] for item in test]==[item["unique_id"] for item in run] for run in runs)
        preds=sum(runs,[])
        rates=[sum(item["correct"] for item in run)/5 for run in runs]
        summary[tag]=dict(n=len(preds),correct=sum(item["correct"] for item in preds),
                          per_run=rates,mean=statistics.mean(rates),std=statistics.pstdev(rates),
                          truncated=sum(item["truncated"] for item in preds))
        if tag!="baseline":
            selected=read("selected_"+tag)
            summary[tag].update(train=len(selected),mean_score=statistics.mean(row["lss_score"] for row in selected),
                                mean_tokens=statistics.mean(row["tokens"] for row in selected),
                                lambdas=dict(Counter(str(row["lam"]) for row in selected)))
    summary["spectrum"]={}
    for lam in grid:
        rows=read(f"teacher_{lam:.1f}")
        summary["spectrum"][str(lam)]=dict(n=len(rows),correct=sum(row["correct"] for row in rows),
            accepted=sum(row["correct"] and not row["truncated"] for row in rows),
            truncated=sum(row["truncated"] for row in rows),mean_tokens=statistics.mean(row["tokens"] for row in rows))
    summary["pool"]=len(read("scores"))
    summary["multiple"]=sum(count>1 for count in Counter(row["unique_id"] for row in read("scores")).values())
    summary["changed"]=sum(first["lam"]!=second["lam"] for first,second in zip(read("selected_mi"),read("selected_random")))
    for tag in ["baseline","random"]:
        summary["paired_vs_"+tag]=dict(Counter(str(int(first["correct"]))+str(int(second["correct"]))
            for repeat in range(1,5) for first,second in zip(read(f"mi_run{repeat}"),read(f"{tag}_run{repeat}"))))
    save("summary",summary)
    print(summary)

if __name__=="__main__":
    for action in sys.argv[1:]:
        if action=="select":
            select()
        elif action in ["mi","random"]:
            train(action)
        elif action.startswith("eval_"):
            tag=action[5:]
            evaluate(out/("checkpoint_"+tag),tag)
        elif action=="report":
            summarize()
        else:
            raise ValueError(action)
        gc.collect()
        torch.cuda.empty_cache()
