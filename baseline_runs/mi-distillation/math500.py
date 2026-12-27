import time
import torch
import os
import sys
from collections import deque
from experiment import load, tokenizer, student, out, read, save, mi, instruction, seed

device="cuda"
limit=8192
stops={151643,151645}

class Decoder:
    def __init__(self,model,capacity,width):
        self.model=model
        self.width=width
        self.capacity=capacity
        config=model.config
        self.dim=config.hidden_size//config.num_attention_heads
        self.slots=torch.arange(width,device=device)
        self.pos=torch.zeros(width,dtype=torch.long,device=device)
        self.ids=torch.zeros_like(self.pos)
        self.cache=torch.zeros(len(model.model.layers),2,width,config.num_key_value_heads,capacity,self.dim,
                               device=device,dtype=torch.bfloat16)
        self.positions=torch.arange(capacity,device=device)
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.logits=self.step()

    def step(self):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        core=self.model.model
        hidden=core.embed_tokens(self.ids).unsqueeze(1)
        cosine,sine=core.rotary_emb(hidden,self.pos[:,None])
        mask=self.positions[None,:]<=self.pos[:,None]
        bias=torch.zeros_like(mask,dtype=hidden.dtype).masked_fill_(~mask,-float("inf"))[:,None,None,:]
        for index,layer in enumerate(core.layers):
            norm=layer.input_layernorm(hidden)
            attn=layer.self_attn
            query=attn.q_proj(norm).view(self.width,-1,1,self.dim)
            key=attn.k_proj(norm).view(self.width,-1,1,self.dim)
            value=attn.v_proj(norm).view(self.width,-1,1,self.dim)
            query,key=apply_rotary_pos_emb(query,key,cosine,sine)
            keys,values=self.cache[index].unbind(0)
            keys[self.slots,:,self.pos,:]=key.squeeze(2)
            values[self.slots,:,self.pos,:]=value.squeeze(2)
            grouped=query.reshape(self.width,2,-1,self.dim)
            scores=torch.matmul(grouped,keys.transpose(-2,-1))*attn.scaling
            attention=torch.softmax(scores+bias,dim=-1,dtype=torch.float32).to(keys.dtype)
            context=torch.matmul(attention,values)
            hidden=hidden+attn.o_proj(context.reshape(self.width,1,-1))
            hidden=hidden+layer.mlp(layer.post_attention_layernorm(hidden))
        return self.model.lm_head(core.norm(hidden[:,0,:]))

    def prefill(self,slot,ids):
        self.fill([(slot,ids)])

    def fill(self,entries):
        longest=max(len(ids)-1 for slot,ids in entries)
        prefix=torch.tensor([ids[:-1]+[151643]*(longest+1-len(ids)) for slot,ids in entries],device=device)
        result=self.model.model(input_ids=prefix,use_cache=True)
        slots=torch.tensor([slot for slot,ids in entries],device=device)
        for index,layer in enumerate(result.past_key_values.layers):
            self.cache[index,0,slots,:,:longest,:]=layer.keys
            self.cache[index,1,slots,:,:longest,:]=layer.values
        self.pos[slots]=torch.tensor([len(ids)-1 for slot,ids in entries],device=device)
        self.ids[slots]=torch.tensor([ids[-1] for slot,ids in entries],device=device)

    def sample(self,uniform):
        self.graph.replay()
        probs=torch.softmax(self.logits.float()/0.6,dim=-1)
        ordered,indices=probs.sort(descending=True,dim=-1)
        sums=ordered.cumsum(-1)
        stop=torch.searchsorted(sums,torch.full_like(uniform,.95)).clamp_max_(sums.shape[1]-1)
        choices=torch.searchsorted(sums,uniform*sums.gather(1,stop)).minimum(stop)
        return indices.gather(1,choices).flatten()

@torch.inference_mode()
def validate(model,tok):
    prompt=mi.build_prompt(tok,"Solve for x: 3x+2=17.",instruction)
    ids=mi.tokenize(tok,prompt)
    runner=Decoder(model,512,8)
    runner.prefill(2,ids)
    for _ in range(6):
        runner.graph.replay()
        reference=model(input_ids=torch.tensor([ids],device=device),use_cache=False,logits_to_keep=1).logits[0,0].float()
        actual=runner.logits[2].float()
        similarity=torch.nn.functional.cosine_similarity(reference,actual,dim=0).item()
        print("cosine",similarity,"top tokens",reference.argmax().item(),actual.argmax().item())
        assert similarity>.999
        ids.append(reference.argmax().item())
        runner.pos[2]+=1
        runner.ids[2]=ids[-1]
    print("Validation passed")

@torch.inference_mode()
def run(model,tok,records,run_seed,name,max_new=limit):
    started=time.time()
    prefixes=[mi.tokenize(tok,mi.build_prompt(tok,row["problem"],instruction)) for row in records]
    results=[[] for row in records]
    pending=deque(range(len(records)))
    seeds=run_seed if isinstance(run_seed,list) else [run_seed]
    draws=[]
    for number in seeds:
        rng=torch.Generator(device=device).manual_seed(number)
        draws.append(torch.rand((len(records)//len(seeds),max_new+16),device=device,generator=rng))
    uniforms=torch.cat(draws+[draws[0][:1]])
    completed=0
    schedule=[(1024,96),(2048,64),(4096,32),(10240,12),(16384,4)]
    if model.config.hidden_size==1536:
        schedule=[(1024,32),(2048,12),(4096,6)]
    for capacity,width in schedule:
        if not pending:
            break
        width=min(width,len(pending))
        runner=Decoder(model,capacity,width)
        postponed=deque()
        active={}
        free=list(reversed(range(width)))
        while active or pending:
            entries=[]
            while free and pending and (entries or not active or len(free)>=min(12,width)):
                index=pending.popleft()
                ids=prefixes[index]+results[index]
                if len(ids)>capacity:
                    postponed.append(index)
                    continue
                slot=free.pop()
                entries.append((slot,ids))
                active[slot]=index
            chunk=max(1,min(16,8192//capacity))
            for start in range(0,len(entries),chunk):
                runner.fill(entries[start:start+chunk])
            if not active:
                break
            indices=[active.get(slot,len(records)) for slot in range(width)]
            counts=[len(results[index]) if index<len(records) else 0 for index in indices]
            values=uniforms[torch.tensor(indices,device=device)[:,None],torch.tensor(counts,device=device)[:,None]+torch.arange(16,device=device)].T.contiguous()
            samples=[]
            for value in values:
                sampled=runner.sample(value[:,None])
                samples.append(sampled)
                runner.ids.copy_(sampled)
                runner.pos.add_(1).clamp_max_(capacity-1)
            for slot,sequence in enumerate(torch.stack(samples,dim=1).tolist()):
                if slot not in active:
                    continue
                index=active[slot]
                for token in sequence:
                    if token in stops:
                        break
                    results[index].append(token)
                    if len(results[index])>=max_new or len(prefixes[index])+len(results[index])>capacity:
                        break
                if token in stops or len(results[index])>=max_new:
                    completed+=1
                    if completed%50==0 or completed==len(records):
                        print(name,completed,"/",len(records),"seconds",round(time.time()-started,1),
                              "generated",sum(map(len,results)),flush=True)
                elif len(prefixes[index])+len(results[index])>capacity:
                    postponed.append(index)
                else:
                    continue
                free.append(slot)
                del active[slot]
        pending=postponed
        del runner
        torch.cuda.empty_cache()
    assert completed==len(records)
    predictions=[]
    for row,tokens in zip(records,results):
        text=tok.decode(tokens,skip_special_tokens=True).strip()
        correct=bool(text) and mi.is_correct_sample(row["problem"],text,row["answer"])
        predictions.append(dict(**row,cot_response=text,tokens=len(tokens),truncated=len(tokens)==max_new,correct=correct))
    return predictions

def evaluate_all(folder,tag):
    model=load(folder,device)
    tok=tokenizer(student)
    records=read("test")
    assert len(records)==500
    missing=[repeat for repeat in range(4) if not (out/f"{tag}_run{repeat+1}.json").exists()]
    if missing:
        rows=run(model,tok,records*len(missing),[seed+repeat for repeat in missing],tag)
        for index,repeat in enumerate(missing):
            save(f"{tag}_run{repeat+1}",rows[index*500:(index+1)*500])
    for repeat in range(4):
        name=f"{tag}_run{repeat+1}"
        rows=read(name)
        print(name,"correct",sum(row["correct"] for row in rows),"truncated",sum(row["truncated"] for row in rows),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="check":
        folder=sys.argv[2] if len(sys.argv)>2 else student
        model=load(folder,device)
        tok=tokenizer(folder)
        validate(model,tok)
        started=time.time()
        data=run(model,tok,read("test")[:96],seed,"test",64)
        print("64 tokens",time.time()-started,"s",data[0]["cot_response"][:90])
    else:
        tag=sys.argv[1]
        evaluate_all(student if tag=="baseline" else out/("checkpoint_"+tag),tag)
