"""
Train a tiny BERT on TinyWorld stories: the same blocks as TinyGPT, without
the causal mask, trained to fill in hidden tokens (masked language modelling).

    python3 training/train_bert.py --out runs/bert

The recipe is BERT's (Devlin et al., 2019): 15 % of the tokens of a story are
chosen. Of those, 80 % are replaced by [MASK], 10 % by a random token and 10 %
are left as they are. The model is scored only on the chosen positions.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

import tinyworld as tw
from model import TinyGPT

VOCAB = tw.VOCAB + ["[MASK]"]
MASK = len(tw.VOCAB)
P_PICK, P_MASK, P_RAND = 0.15, 0.8, 0.1


def make_dataset(n, seed):
    """n stories as token ids, cut to N_CTX tokens and right-padded with <end>."""
    rng = random.Random(seed)
    data = np.full((n, tw.N_CTX), tw.END, dtype=np.int64)
    length = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ids = tw.encode(tw.sample_story(rng))[: tw.N_CTX]
        data[i, : len(ids)] = ids
        length[i] = len(ids)
    return torch.from_numpy(data), torch.from_numpy(length)


def corrupt(x, length, g):
    """BERT's masking. Returns (corrupted input, chosen positions)."""
    B, T = x.shape
    pos = torch.arange(T)[None, :]
    can = (pos >= 1) & (pos < length[:, None])                 # never <s>, never padding
    chosen = (torch.rand(B, T, generator=g) < P_PICK) & can
    none = ~chosen.any(1)                                      # every story teaches something
    if none.any():
        pick = (torch.rand(B, generator=g) * (length - 1).float()).long() + 1
        chosen[none, pick[none]] = True
    r = torch.rand(B, T, generator=g)
    xin = x.clone()
    xin[chosen & (r < P_MASK)] = MASK
    swap = chosen & (r >= P_MASK) & (r < P_MASK + P_RAND)
    xin[swap] = torch.randint(0, len(tw.VOCAB), (int(swap.sum()),), generator=g)
    return xin, chosen


@torch.no_grad()
def evaluate(model, n_stories=1500, seed=12345):
    """Hide exactly one token and see whether the model restores it.

      left   the drink or animal in an "orders"/"feeds" sentence whose fact was stated EARLIER
      right  the drink or animal in a "likes"/"keeps" sentence that is acted on LATER
      dot    a full stop
    The first two have exactly one right answer; "right" can only be found by reading ahead.
    """
    model.eval()
    rng = random.Random(seed)
    rows, kinds, gold = [], [], []
    for _ in range(n_stories):
        s = tw.sample_story(rng)[: tw.N_CTX]
        n_sent = (len(s) - 1) // 4
        seen = {}
        for k in range(n_sent):
            name, verb, val = s[1 + 4 * k], s[2 + 4 * k], s[3 + 4 * k]
            if 4 + 4 * k >= len(s):
                break
            rel, p = tw.REL_OF[verb], 3 + 4 * k
            if (name, rel) in seen:
                kinds.append("left"); rows.append((s, p)); gold.append(val)
            else:
                later = any(s[1 + 4 * j] == name and tw.REL_OF[s[2 + 4 * j]] == rel
                            for j in range(k + 1, n_sent) if 3 + 4 * j < len(s))
                if later:
                    kinds.append("right"); rows.append((s, p)); gold.append(val)
            seen[(name, rel)] = val
        if n_sent:
            kinds.append("dot"); rows.append((s, 4)); gold.append(".")
    T = max(len(s) for s, _ in rows)
    ids = torch.full((len(rows), T), tw.END, dtype=torch.long)
    valid = torch.zeros((len(rows), T), dtype=torch.bool)
    for i, (s, p) in enumerate(rows):
        ids[i, : len(s)] = torch.tensor(tw.encode(s)); valid[i, : len(s)] = True
        ids[i, p] = MASK
    logp = F.log_softmax(model(ids, valid=valid), -1)
    out = {}
    for i, (s, p) in enumerate(rows):
        st = out.setdefault(kinds[i], dict(n=0, acc=0.0, p=0.0))
        st["n"] += 1
        st["acc"] += float(VOCAB[int(logp[i, p].argmax())] == gold[i])
        st["p"] += float(logp[i, p, tw.STOI[gold[i]]].exp())
    model.train()
    return {k: dict(n=v["n"], acc=v["acc"] / v["n"], p=v["p"] / v["n"]) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bert")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--d_model", type=int, default=48)
    ap.add_argument("--n_layer", type=int, default=2)
    ap.add_argument("--n_head", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=200000)
    ap.add_argument("--threads", type=int, default=1, help="1 makes a run repeatable; 0 uses all cores")
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(a.threads or max(1, os.cpu_count() or 1))
    os.makedirs(a.out, exist_ok=True)
    data, length = make_dataset(a.n_train, seed=2000 + a.seed)
    model = TinyGPT(len(VOCAB), tw.N_CTX, a.d_model, a.n_layer, a.n_head, causal=False)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=no_decay, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.98))

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    g = torch.Generator().manual_seed(a.seed)
    log, t0 = [], time.time()
    pos = torch.arange(tw.N_CTX)[None, :]
    for step in range(a.steps + 1):
        if step % 1000 == 0 or step == a.steps:
            ev = evaluate(model)
            print(f"  step {step:6d} | " + " | ".join(f"{k} acc {v['acc']:.3f} p {v['p']:.3f}" for k, v in sorted(ev.items()))
                  + f" | {time.time()-t0:.0f}s", flush=True)
        if step == a.steps:
            break
        for gi in opt.param_groups:
            gi["lr"] = lr_at(step)
        idx = torch.randint(0, a.n_train, (a.batch,), generator=g)
        x, ln = data[idx], length[idx]
        xin, chosen = corrupt(x, ln, g)
        logits = model(xin, valid=pos < ln[:, None])
        loss = F.cross_entropy(logits[chosen], x[chosen])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        log.append(round(loss.item(), 5))
    ev = evaluate(model, 4000, seed=999)
    torch.save(dict(cfg=model.cfg, state=model.state_dict(), step=a.steps, eval=ev, vocab=VOCAB), f"{a.out}/bert.pt")
    json.dump(dict(args=vars(a), loss=log, params=model.n_params(), seconds=time.time() - t0, eval=ev), open(f"{a.out}/log.json", "w"))
    print(f"done {a.out}: params {model.n_params()} | {time.time()-t0:.0f}s | " + json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()
