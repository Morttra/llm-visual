"""
Train TinyGPT on TinyWorld stories and save checkpoints along the way.

    python3 training/train.py --out runs/main

The defaults are the settings of the model on the page (48 numbers per vector,
2 layers, 2 heads per layer, 8,000 steps of 256 stories, seed 0). Each
checkpoint stores the full weights, so the page can show how the attention
patterns emerge during training.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

import tinyworld as tw
from model import TinyGPT


def make_dataset(n, seed):
    """n stories as token ids.

    Each row holds N_CTX input tokens plus one more (the target of the last
    input). Shorter stories are right-padded with <end>; longer ones are cut
    off, exactly as text is cut to the context window when training real LMs.
    """
    rng = random.Random(seed)
    width = tw.N_CTX + 1
    data = np.full((n, width), tw.END, dtype=np.int64)
    length = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ids = tw.encode(tw.sample_story(rng))[:width]
        data[i, : len(ids)] = ids
        length[i] = len(ids)
    return torch.from_numpy(data), torch.from_numpy(length)


def loss_fn(model, batch, length):
    x, y = batch[:, :-1], batch[:, 1:]
    logits = model(x)
    # only score real story tokens (up to and including the first <end>)
    valid = torch.arange(y.shape[1])[None, :] < (length[:, None] - 1)
    loss = F.cross_entropy(logits[valid], y[valid])
    return loss


@torch.no_grad()
def evaluate(model, n_stories=1500, seed=12345):
    """Compare the model with the true generator on fresh stories.

    Returns, per kind of decision: mean cross-entropy, mean KL to the true
    distribution, and (for forced decisions) accuracy.
    """
    model.eval()
    rng = random.Random(seed)
    stories = [tw.sample_story(rng)[: tw.N_CTX + 1] for _ in range(n_stories)]
    stats = {}
    tot_ce = tot_h = tot_n = 0.0
    maxlen = max(len(s) for s in stories)
    ids = torch.full((n_stories, maxlen), tw.END, dtype=torch.long)
    for i, s in enumerate(stories):
        ids[i, : len(s)] = torch.tensor(tw.encode(s))
    logp = F.log_softmax(model(ids[:, :-1]), -1).numpy()
    for i, s in enumerate(stories):
        for t in range(1, len(s)):
            true, kind = tw.next_dist(s[:t])
            lp = logp[i, t - 1]
            ce = -lp[tw.STOI[s[t]]]
            h = -sum(p * math.log(p) for p in true.values() if p > 0)
            kl = sum(p * (math.log(p) - lp[tw.STOI[w]]) for w, p in true.items() if p > 0)
            st = stats.setdefault(kind, dict(n=0, ce=0.0, kl=0.0, acc=0.0, pfav=0.0))
            st["n"] += 1; st["ce"] += ce; st["kl"] += kl
            st["acc"] += float(tw.VOCAB[int(lp.argmax())] == s[t])
            if kind == "prior":
                fav = max(true, key=true.get)
                st["pfav"] += math.exp(lp[tw.STOI[fav]])
            tot_ce += ce; tot_h += h; tot_n += 1
    out = {k: {m: (float(v[m]) / v["n"] if m != "n" else v["n"]) for m in v} for k, v in stats.items()}
    out["_all"] = dict(ce=float(tot_ce / tot_n), entropy=float(tot_h / tot_n), n=tot_n)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--d_model", type=int, default=48)
    ap.add_argument("--n_layer", type=int, default=2)
    ap.add_argument("--n_head", type=int, default=2)
    ap.add_argument("--d_mlp", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=200000)
    ap.add_argument("--ckpt_steps", default="50,100,200,300,400,600,800,1000,1500,2000,3000,4000,6000",
                    help="steps at which to save the model, besides the first and the last")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--threads", type=int, default=1, help="1 makes a run repeatable; 0 uses all cores")
    ap.add_argument("--tie", action="store_true", help="share the embedding table with the unembedding")
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(a.threads or max(1, os.cpu_count() or 1))
    os.makedirs(a.out, exist_ok=True)

    data, length = make_dataset(a.n_train, seed=1000 + a.seed)
    model = TinyGPT(len(tw.VOCAB), tw.N_CTX, a.d_model, a.n_layer, a.n_head, a.d_mlp or None, tie=a.tie)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd),
                             dict(params=no_decay, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.98))

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    ckpt_steps = sorted({int(s) for s in a.ckpt_steps.split(",") if s} | {0, a.steps})
    log = []
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    ema = None
    for step in range(a.steps + 1):
        if step in ckpt_steps:
            ev = evaluate(model)
            torch.save(dict(cfg=model.cfg, state=model.state_dict(), step=step, eval=ev),
                       f"{a.out}/ckpt_{step:06d}.pt")
            if not a.quiet:
                r, pr = ev.get("recall", {}), ev.get("prior", {})
                print(f"  ckpt {step:6d} | ce {ev['_all']['ce']:.4f} (floor {ev['_all']['entropy']:.4f})"
                      f" | recall acc {r.get('acc', 0):.3f} kl {r.get('kl', 0):.3f}"
                      f" | prior p(fav) {pr.get('pfav', 0):.2f}", flush=True)
        if step == a.steps:
            break
        for gi in opt.param_groups:
            gi["lr"] = lr_at(step)
        idx = torch.randint(0, a.n_train, (a.batch,), generator=g)
        loss = loss_fn(model, data[idx], length[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        log.append(round(loss.item(), 5))
    json.dump(dict(args=vars(a), loss=log, params=model.n_params(), seconds=time.time() - t0),
              open(f"{a.out}/log.json", "w"))
    ev = evaluate(model, 3000, seed=999)
    json.dump(ev, open(f"{a.out}/final_eval.json", "w"), indent=1)
    print(f"done {a.out}: params {model.n_params()} | {time.time()-t0:.0f}s | ce {ev['_all']['ce']:.4f}"
          f" floor {ev['_all']['entropy']:.4f} | recall acc {ev['recall']['acc']:.4f}"
          f" | prior p(fav) {ev['prior']['pfav']:.3f}", flush=True)


if __name__ == "__main__":
    main()
