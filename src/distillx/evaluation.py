"""Exact-match evaluation and paired bootstrap over per-example outcomes."""
import random
from .data import canonical

def score(rows):
    evaluated=[r for r in rows if "answer" in r and "response" in r]
    if not evaluated: raise ValueError("No independently answerable records")
    values=[int(canonical(str(r["answer"]))==canonical(str(r["response"]))) for r in evaluated]
    return {"count":len(values),"correct":sum(values),"accuracy":sum(values)/len(values)}

def paired_bootstrap(a,b,seed=42,samples=2000):
    if not a or len(a)!=len(b): raise ValueError("Paired results must have equal nonzero lengths")
    rng=random.Random(seed); n=len(a); differences=[x-y for x,y in zip(a,b)]
    draws=sorted(sum(differences[rng.randrange(n)] for _ in range(n))/n for _ in range(samples))
    return {"difference":sum(differences)/n,"ci_95":[draws[int(.025*(samples-1))],draws[int(.975*(samples-1))]],"samples":samples,"seed":seed}
