import argparse, json
from pathlib import Path
from .data import load, save, verify, split, contamination, manifest
from .toy import run

def main():
    p=argparse.ArgumentParser(prog="distillx"); sub=p.add_subparsers(dest="command",required=True)
    toy=sub.add_parser("toy",help="Run reproducible categorical training example"); toy.add_argument("--output",default="artifacts/toy.json"); toy.add_argument("--steps",type=int,default=120); toy.add_argument("--seed",type=int,default=7)
    data=sub.add_parser("data"); ds=data.add_subparsers(dest="action",required=True)
    v=ds.add_parser("verify"); v.add_argument("--dataset",required=True); v.add_argument("--output",required=True)
    s=ds.add_parser("split"); s.add_argument("--dataset",required=True); s.add_argument("--output-dir",required=True); s.add_argument("--seed",type=int,default=42)
    teacher=sub.add_parser("teacher"); ts=teacher.add_subparsers(dest="action",required=True); gen=ts.add_parser("generate"); gen.add_argument("--config",required=True)
    train=sub.add_parser("train"); tr=train.add_subparsers(dest="action",required=True)
    for name in ("response","logits","on-policy","adaptive"):
        cmd=tr.add_parser(name); cmd.add_argument("--config",required=True)
    evaluate=sub.add_parser("evaluate"); evaluate.add_argument("--dataset",required=True)
    args=p.parse_args()
    if args.command in ("teacher","train"):
        cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
        if args.command=="teacher":
            from .teacher import generate
            print(json.dumps(generate(cfg),indent=2))
        else:
            from .training import train as train_model
            print(json.dumps(train_model(cfg,args.action),indent=2))
        return
    if args.command=="evaluate":
        from .evaluation import score
        print(json.dumps(score(load(args.dataset)),indent=2)); return
    if args.command=="toy": print(json.dumps(run(args.output,args.steps,args.seed),indent=2))
    elif args.action=="verify":
        rows=load(args.dataset)
        for r in rows: r["verification"]=verify(r)
        save(args.output,rows); print(json.dumps({"manifest":manifest(args.output),"counts":{k:sum(r["verification"]==k for r in rows) for k in ["verified","rejected","unverified","invalid"]}},indent=2))
    else:
        parts=split(load(args.dataset),args.seed); collisions=contamination(parts)
        if collisions: raise SystemExit("Cross-split prompt contamination detected; fix group IDs before writing")
        for name,rows in parts.items(): save(Path(args.output_dir)/(name+".jsonl"),rows)
        print(json.dumps({n:manifest(Path(args.output_dir)/(n+".jsonl")) for n in parts},indent=2))
if __name__=="__main__": main()
