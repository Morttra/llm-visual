"""Write reference outputs from the PyTorch model so the JavaScript port can be checked against it."""
import json, random, sys, glob, os
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
import tinyworld as tw
from analyze import load

run = sys.argv[1]
path = sorted(glob.glob(os.path.join(run, "ckpt_*.pt")))[-1]
model, ck = load(path)
rng = random.Random(3)
cases = []
prompts = [["<s>"], "<s> Kari likes milk . Ola likes tea . Kari orders".split()]
for _ in range(12):
    s = tw.sample_story(rng)[: tw.N_CTX]
    prompts.append(s[: rng.randint(2, len(s))])
for words in prompts:
    ids = torch.tensor([tw.encode(words)])
    cache = []
    with torch.no_grad():
        logits = model(ids, cache=cache)[0]
        abl = model(ids, ablate={0: [1], 1: [0]}, ablate_mlp=(1,))[0]
    cases.append(dict(
        words=words,
        logits=logits.tolist(),
        logits_ablated=abl[-1].tolist(),
        att=[c["att"][0].tolist() for c in cache[1:]],
        resid=[c["resid"][0, -1].tolist() for c in cache[1:]],
    ))
json.dump(dict(ckpt=path, cases=cases), open(os.path.join(os.path.dirname(__file__), "parity.json"), "w"))
print("wrote", len(cases), "cases from", path)
