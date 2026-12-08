"""A tiny exact categorical distillation experiment, not a language-model benchmark."""
import json, random, time
from pathlib import Path
from .losses import forward_gradient, objective, softmax

def run(output, steps=120, seed=7):
    rng=random.Random(seed); teacher=[2.,0.,-1.]; target=0
    student=[rng.uniform(-.2,.2) for _ in teacher]; initial=student[:]; start=time.perf_counter()
    for _ in range(steps):
        grad=forward_gradient(teacher,student,target,alpha=.25,temperature=2.)
        student=[x-.15*g for x,g in zip(student,grad)]
    report={"experiment":"synthetic categorical forward KL", "seed":seed,"steps":steps,"temperature":2,"alpha":.25,"teacher_logits":teacher,"initial_logits":initial,"final_logits":student,"initial_loss":objective(teacher,initial,target,.25,2),"final_loss":objective(teacher,student,target,.25,2),"teacher_distribution":softmax(teacher),"student_distribution":softmax(student),"elapsed_seconds":time.perf_counter()-start,"limitations":"Synthetic categorical example; not an LLM training or capability result."}
    p=Path(output); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
