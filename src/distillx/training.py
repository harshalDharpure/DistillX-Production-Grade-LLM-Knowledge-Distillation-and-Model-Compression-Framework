"""Minimal full-parameter causal-LM SFT and online token-level distillation."""
import json, time
from pathlib import Path
from .data import load
from .models import dependencies,load_model,load_tokenizer,ensure_alignment,prompt_ids

def token_loss(student, teacher, labels, mask, alpha, temperature, direction):
    import torch
    import torch.nn.functional as F
    if temperature<=0 or not 0<=alpha<=1: raise ValueError("Invalid temperature or alpha")
    if not mask.any(): raise ValueError("Empty response mask")
    s=student.float(); target=labels.long(); m=mask.bool()
    ce=F.cross_entropy(s[m],target[m])
    if teacher is None: return ce
    if student.shape!=teacher.shape: raise ValueError("Teacher and student logits differ")
    ls=F.log_softmax(s[m]/temperature,dim=-1); lt=F.log_softmax(teacher.float()[m]/temperature,dim=-1)
    if direction=="forward": divergence=(lt.exp()*(lt-ls)).sum(-1).mean()
    elif direction=="reverse": divergence=(ls.exp()*(ls-lt)).sum(-1).mean()
    else: raise ValueError("Unknown KL direction")
    return alpha*ce+(1-alpha)*temperature**2*divergence

def train(cfg, mode):
    torch,_,_=dependencies(); torch.manual_seed(cfg.get("seed",42)); device=cfg.get("device","cpu")
    if not cfg.get("student_revision"): raise ValueError("Pin student_revision")
    tok=load_tokenizer(cfg["student"],cfg["student_revision"]); student=load_model(cfg["student"],cfg["student_revision"],device); student.train()
    teacher=None
    if mode in ("logits","on-policy","adaptive"):
        if not cfg.get("teacher_revision"): raise ValueError("Pin teacher_revision")
        tt=load_tokenizer(cfg["teacher"],cfg["teacher_revision"]); ensure_alignment(tok,tt)
        teacher=load_model(cfg["teacher"],cfg["teacher_revision"],device); teacher.eval()
        for param in teacher.parameters(): param.requires_grad_(False)
    optim=torch.optim.AdamW(student.parameters(),lr=cfg.get("learning_rate",1e-5)); rows=load(cfg["dataset"])
    if not rows: raise ValueError("Empty dataset")
    output=Path(cfg["output"]); output.mkdir(parents=True,exist_ok=True); steps=0; history=[]; teacher_seconds=0.; start=time.perf_counter()
    for epoch in range(cfg.get("epochs",1)):
        for row in rows:
            prompt=prompt_ids(tok,row["prompt"])
            if mode=="on-policy":
                student.eval()
                with torch.no_grad():
                    x=torch.tensor([prompt],device=device); generated=student.generate(x,max_new_tokens=cfg.get("max_new_tokens",64),do_sample=True,temperature=cfg.get("rollout_temperature",1.0),pad_token_id=tok.eos_token_id)
                    ids=generated[0].tolist()
                student.train()
            else:
                response=row.get("response","")
                if not response: continue
                ids=prompt+tok.encode(response,add_special_tokens=False)+([tok.eos_token_id] if tok.eos_token_id is not None else [])
            limit=min(cfg.get("max_length",1024),getattr(student.config,"max_position_embeddings",10**9),getattr(teacher.config,"max_position_embeddings",10**9) if teacher else 10**9)
            if len(ids)>limit: continue
            if len(ids)<=len(prompt): continue
            x=torch.tensor([ids],device=device); labels=x[:,1:]; mask=torch.arange(1,len(ids),device=device).unsqueeze(0)>=len(prompt)
            teacher_logits=None
            if teacher:
                if device.startswith("cuda"): torch.cuda.synchronize()
                t0=time.perf_counter()
                with torch.no_grad(): teacher_logits=teacher(x).logits[:,:-1,:]
                if device.startswith("cuda"): torch.cuda.synchronize()
                teacher_seconds+=time.perf_counter()-t0
            alpha=cfg.get("alpha",.5); temperature=cfg.get("temperature",2.)
            if mode=="adaptive":
                # User-supplied validated difficulty in [0,1], never test-derived.
                difficulty=float(row.get("difficulty",.5))
                if not 0<=difficulty<=1: raise ValueError("difficulty must be in [0,1]")
                temperature=cfg.get("temperature_min",1.)+difficulty*(cfg.get("temperature_max",3.)-cfg.get("temperature_min",1.))
            logits=student(x).logits[:,:-1,:]
            loss=token_loss(logits,teacher_logits,labels,mask,alpha,temperature,cfg.get("direction","forward"))
            optim.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(),1.); optim.step(); steps+=1
            history.append({"step":steps,"loss":float(loss.detach()),"temperature":temperature})
    if not steps: raise ValueError("No trainable examples (empty responses, empty rollouts or context limit)")
    student.save_pretrained(output); tok.save_pretrained(output)
    report={"mode":mode,"steps":steps,"teacher_forward_seconds":teacher_seconds,"total_seconds":time.perf_counter()-start,"config":cfg,"history":history,"rollout_policy":"student sampled trajectories" if mode=="on-policy" else None}
    (output/"run.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); return report
