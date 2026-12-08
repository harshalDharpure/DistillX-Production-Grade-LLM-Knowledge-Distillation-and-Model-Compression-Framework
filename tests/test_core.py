import math, tempfile, unittest
from pathlib import Path
from distillx.losses import log_softmax, softmax, cross_entropy, kl, entropy, objective, forward_gradient, masked_objective, agreement
from distillx.data import verify, split, contamination, save, load, manifest
from distillx.toy import run

class LossTests(unittest.TestCase):
    def test_stability(self):
        p=softmax([1000,0,-1000]); self.assertAlmostEqual(sum(p),1); self.assertTrue(all(math.isfinite(x) for x in log_softmax([1000,0,-1000])))
    def test_identical_and_reverse(self):
        for t in (.1,1,4):
            self.assertAlmostEqual(kl([1,2],[1,2],t),0); self.assertAlmostEqual(kl([1,2],[1,2],t,"reverse"),0)
        self.assertGreater(kl([5,0],[0,5],1,"reverse"),0)
    def test_gradient(self):
        a=[1.2,-1,.4]; b=[-.5,.7,.1]; eps=1e-6
        for temperature in (.5,1,3):
            g=forward_gradient(a,b,1,.4,temperature)
            for i in range(len(b)):
                x=b[:]; x[i]+=eps; y=b[:]; y[i]-=eps
                numeric=(objective(a,x,1,.4,temperature)-objective(a,y,1,.4,temperature))/(2*eps)
                self.assertAlmostEqual(g[i],numeric,places=6)
    def test_example(self):
        self.assertAlmostEqual(objective([0,0],[0,0],0,.5,1),math.log(2)/2)
        self.assertEqual(forward_gradient([0,0],[0,0],0,.5,1),[-.25,.25])
        self.assertAlmostEqual(entropy([0,0]),math.log(2))
    def test_mask_and_alignment(self):
        t=[[2,0],[1,2]]; s=[[0,1],[2,1]]
        self.assertAlmostEqual(masked_objective(t,s,[0,1],[1,0]),objective(t[0],s[0],0))
        self.assertEqual(agreement(t,s,[1,0]),0)
        with self.assertRaises(ValueError): masked_objective(t,s,[0,1],[0,0])
        with self.assertRaises(ValueError): kl([1],[1,2])
        with self.assertRaises(ValueError): softmax([1],0)

class DataTests(unittest.TestCase):
    def test_verify(self):
        self.assertEqual(verify({"prompt":"x","response":"  YES ","answer":"yes"}),"verified")
        self.assertEqual(verify({"prompt":"x","response":"no","answer":"yes"}),"rejected")
        self.assertEqual(verify({"prompt":"x","response":"yes"}),"unverified")
    def test_group_split_and_leak(self):
        rows=[{"prompt":str(i),"group_id":str(i//2)} for i in range(30)]
        parts=split(rows); self.assertEqual(parts,split(rows)); self.assertFalse(contamination(parts))
        groups=[{r["group_id"] for r in part} for part in parts.values()]
        self.assertTrue(all(not groups[i]&groups[j] for i in range(3) for j in range(i+1,3)))
        self.assertTrue(contamination({"train":[{"prompt":"Hello  world"}],"test":[{"prompt":"hello world"}]}))
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.jsonl"; save(p,[{"prompt":"x"}]); self.assertEqual(load(p),[{"prompt":"x"}]); self.assertEqual(manifest(p)["records"],1); self.assertEqual(len(manifest(p)["sha256"]),64)
    def test_toy(self):
        with tempfile.TemporaryDirectory() as d:
            report=run(Path(d)/"result.json"); self.assertLess(report["final_loss"],report["initial_loss"])

if __name__=="__main__": unittest.main()
