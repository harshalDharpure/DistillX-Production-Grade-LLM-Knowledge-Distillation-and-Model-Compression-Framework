"""JSONL provenance, verification, grouped splitting and manifests."""
import hashlib, json, random
from pathlib import Path

def canonical(text): return " ".join(text.casefold().split())
def digest(data): return hashlib.sha256(data).hexdigest()
def load(path):
    with open(path, encoding="utf-8") as f: return [json.loads(line) for line in f if line.strip()]
def save(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")
def verify(row):
    # Exact-answer checks only; uncheckable responses remain unverified.
    if not str(row.get("prompt","")).strip() or not str(row.get("response","")).strip(): return "invalid"
    if "answer" not in row: return "unverified"
    return "verified" if canonical(str(row["response"])) == canonical(str(row["answer"])) else "rejected"
def split(rows, seed=42):
    groups={}
    for r in rows:
        key=str(r.get("group_id") or digest(canonical(r["prompt"]).encode()))
        groups.setdefault(key,[]).append(r)
    keys=sorted(groups); random.Random(seed).shuffle(keys)
    # Group assignment is deterministic; small datasets may have empty splits.
    n=len(keys); a=int(n*.8); b=int(n*.9)
    return {name:[r for k in ks for r in groups[k]] for name,ks in (("train",keys[:a]),("validation",keys[a:b]),("test",keys[b:]))}
def contamination(splits):
    seen={}; collisions=[]
    for name, rows in splits.items():
        for r in rows:
            key=canonical(r["prompt"])
            if key in seen and seen[key]!=name: collisions.append((seen[key],name,key))
            seen[key]=name
    return collisions
def manifest(path):
    p=Path(path); raw=p.read_bytes()
    return {"schema_version":1,"file":p.name,"sha256":digest(raw),"records":len(load(p))}
