"""Write reference outputs from the PyTorch BERT so the JavaScript port can be checked against it."""
import json, random, sys, os
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
import tinyworld as tw
from model import TinyGPT

run = sys.argv[1]
ck = torch.load(os.path.join(run, "bert.pt"), map_location="cpu", weights_only=False)
model = TinyGPT(**ck["cfg"]); model.load_state_dict(ck["state"]); model.eval()
vocab = ck["vocab"]; MASK = vocab.index("[MASK]")
rng = random.Random(5)


def r6(x):
    """Six decimals are far more than the test needs and keep the file small."""
    return [r6(v) for v in x] if isinstance(x, list) else round(x, 6)


cases = []
for n in range(14):
    words = tw.sample_story(rng)[: tw.N_CTX]
    k = 1 if n < 8 else 3
    hide = rng.sample(range(1, len(words)), k)
    shown = [("[MASK]" if i in hide else w) for i, w in enumerate(words)]
    ids = torch.tensor([[vocab.index(w) for w in shown]])
    cache = []
    with torch.no_grad():
        logits = model(ids, cache=cache)[0]
    cases.append(dict(words=words, shown=shown, hide=hide, logits=r6(logits.tolist()), att=[r6(c["att"][0].tolist()) for c in cache[1:]]))
json.dump(dict(cases=cases), open(os.path.join(os.path.dirname(__file__), "parity_bert.json"), "w"), separators=(",", ":"))
print("wrote", len(cases), "cases")
