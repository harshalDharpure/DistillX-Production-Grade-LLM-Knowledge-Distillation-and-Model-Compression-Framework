"""Resumable local generation with per-input provenance."""
import hashlib, json, random
from pathlib import Path
from .models import dependencies,load_model,load_tokenizer,prompt_ids
from .data import load,canonical

def generate(cfg):
    torch,_,_=dependencies(); random.seed(cfg.get("seed",42)); torch.manual_seed(cfg.get("seed",42))
    model=load_model(cfg["model"],cfg.get("revision"),cfg.get("device","cpu")); model.eval()
    tok=load_tokenizer(cfg["model"],cfg.get("revision")); out=Path(cfg["output"]); out.parent.mkdir(parents=True,exist_ok=True)
    done={r["generation_key"] for r in load(out)} if out.exists() else set()
    seen={canonical(r["response"]) for r in load(out)} if out.exists() else set()
    settings={k:cfg.get(k) for k in ("model","revision","seed","max_new_tokens","temperature","samples")}
    if not cfg.get("revision"): raise ValueError("Pin teacher revision to a model commit for reproducibility")
    with out.open("a",encoding="utf-8") as f:
        for row in load(cfg["input"]):
            ids=prompt_ids(tok,row["prompt"]); max_new=cfg.get("max_new_tokens",128)
            if len(ids)+max_new>getattr(model.config,"max_position_embeddings",10**9): raise ValueError("Prompt and output exceed context limit")
            for sample in range(cfg.get("samples",1)):
                key=hashlib.sha256(json.dumps([row,settings,sample],sort_keys=True).encode()).hexdigest()
                if key in done: continue
                # Independent per-item seed keeps resumed jobs deterministic.
                torch.manual_seed(int(key[:8],16)); x=torch.tensor([ids],device=cfg.get("device","cpu"))
                temperature=cfg.get("temperature",0)
                opts={"max_new_tokens":max_new,"do_sample":temperature>0,"pad_token_id":tok.eos_token_id}
                if temperature>0: opts["temperature"]=temperature
                with torch.inference_mode(): result=model.generate(x,**opts)
                response=tok.decode(result[0,len(ids):],skip_special_tokens=True).strip()
                record={**row,"response":response,"generation_key":key,"teacher_model":cfg["model"],"teacher_revision":cfg["revision"],"generation_settings":settings,"duplicate_response":canonical(response) in seen}
                f.write(json.dumps(record,ensure_ascii=False)+"\n"); f.flush(); seen.add(canonical(response)); done.add(key)
    return {"output":str(out),"generated_total":len(done)}
