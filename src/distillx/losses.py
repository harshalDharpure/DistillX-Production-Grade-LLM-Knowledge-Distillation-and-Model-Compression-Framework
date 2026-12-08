"""Reference implementations on finite categorical distributions, in natural log units."""
import math

def log_softmax(logits, temperature=1.0):
    if not logits or temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("nonempty logits and finite positive temperature required")
    if not all(math.isfinite(x) for x in logits):
        raise ValueError("logits must be finite")
    scaled = [x / temperature for x in logits]
    maximum = max(scaled)
    z = maximum + math.log(sum(math.exp(x - maximum) for x in scaled))
    return [x - z for x in scaled]

def softmax(logits, temperature=1.0):
    return [math.exp(x) for x in log_softmax(logits, temperature)]

def cross_entropy(logits, target, temperature=1.0):
    if target < 0 or target >= len(logits):
        raise ValueError("target outside vocabulary")
    return -log_softmax(logits, temperature)[target]

def kl(teacher, student, temperature=1.0, direction="forward"):
    if len(teacher) != len(student):
        raise ValueError("vocabulary dimensions differ")
    lt, ls = log_softmax(teacher, temperature), log_softmax(student, temperature)
    if direction == "forward":
        return sum(math.exp(a) * (a-b) for a,b in zip(lt,ls))
    if direction == "reverse":
        return sum(math.exp(b) * (b-a) for a,b in zip(lt,ls))
    raise ValueError("direction must be forward or reverse")

def entropy(logits, temperature=1.0):
    ls = log_softmax(logits, temperature)
    return -sum(math.exp(x)*x for x in ls)

def objective(teacher, student, target, alpha=0.5, temperature=1.0, direction="forward"):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    return alpha*cross_entropy(student,target)+(1-alpha)*temperature**2*kl(teacher,student,temperature,direction)

def forward_gradient(teacher, student, target, alpha=0.5, temperature=1.0):
    # d/d student logits of alpha CE + (1-alpha) T? KL(p||q).
    p, q, s = softmax(teacher,temperature), softmax(student,temperature), softmax(student)
    return [alpha*(x-(i==target))+(1-alpha)*temperature*(y-z) for i,(x,y,z) in enumerate(zip(s,q,p))]

def masked_objective(teachers, students, targets, mask, **kwargs):
    if not (len(teachers)==len(students)==len(targets)==len(mask)):
        raise ValueError("sequence lengths differ")
    losses = [objective(t,s,y,**kwargs) for t,s,y,m in zip(teachers,students,targets,mask) if m]
    if not losses:
        raise ValueError("mask contains no supervised tokens")
    return sum(losses)/len(losses)

def agreement(teachers, students, mask):
    if not (len(teachers)==len(students)==len(mask)):
        raise ValueError("sequence lengths differ")
    pairs = [(t,s) for t,s,m in zip(teachers,students,mask) if m]
    if not pairs: raise ValueError("empty mask")
    if any(len(t)!=len(s) or not t for t,s in pairs): raise ValueError("vocabulary dimensions differ")
    return sum(max(range(len(t)),key=t.__getitem__)==max(range(len(s)),key=s.__getitem__) for t,s in pairs)/len(pairs)
