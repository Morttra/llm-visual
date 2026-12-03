"""
What does each attention head do? Measure it instead of guessing.

For fresh stories we label every position by its role and report, per head,
how much attention flows from one role to another, and what breaks when the
head is switched off.

    python3 training/analyze.py runs/main/ckpt_008000.pt
"""
import random, sys, math
import numpy as np
import torch
import torch.nn.functional as F

import tinyworld as tw
from model import TinyGPT


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = TinyGPT(**{k: cfg[k] for k in ("vocab", "n_ctx", "d_model", "n_layer", "n_head", "d_mlp")}, tie=cfg.get("tie", False))
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck


def annotate(story):
    """Role of every token: bos | name | verb | value | dot | end, plus its sentence."""
    info = [dict(role="bos")]
    for i in range(1, len(story)):
        w = story[i]
        if w == "<end>":
            info.append(dict(role="end")); continue
        k = (i - 1) % 4
        s = (i - 1) // 4
        name = story[1 + 4 * s]
        verb = story[2 + 4 * s] if 2 + 4 * s < len(story) else None
        info.append(dict(role=("name", "verb", "value", "dot")[k], sent=s, name=name,
                         rel=tw.REL_OF.get(verb), word=w))
    return info


@torch.no_grad()
def head_table(model, n=600, seed=7):
    rng = random.Random(seed)
    L, H = model.cfg["n_layer"], model.cfg["n_head"]
    acc = {}
    sharp = np.zeros((L, H, 2))       # fraction of recall slots where the head puts > 0.8 on the right value
    def add(key, l, h, val):
        a = acc.setdefault(key, np.zeros((L, H, 2)))
        a[l, h, 0] += val; a[l, h, 1] += 1
    for _ in range(n):
        story = tw.sample_story(rng)[: tw.N_CTX + 1]
        info = annotate(story)
        T = min(len(story) - 1, tw.N_CTX)
        ids = torch.tensor([tw.encode(story[:T])])
        cache = []
        model(ids, cache=cache)
        known = {}   # (name, rel) -> positions of value tokens seen so far
        for t in range(1, T):
            it = info[t]
            atts = [cache[l + 1]["att"][0].numpy() for l in range(L)]
            for l in range(L):
                for h in range(H):
                    row = atts[l][h, t]
                    if it["role"] == "verb":
                        add("verb  -> its own name (1 back)", l, h, row[t - 1])
                        if (it["name"], it["rel"]) in known:        # a recall slot
                            src = known[(it["name"], it["rel"])]
                            right = row[src].sum()
                            add("recall slot -> the right value", l, h, right)
                            same_cat = [p for p in range(t) if info[p]["role"] == "value" and info[p]["rel"] == it["rel"] and p not in src]
                            other = [p for p in range(t) if info[p]["role"] == "value" and info[p]["rel"] != it["rel"]]
                            add("recall slot -> wrong value, same kind", l, h, row[same_cat].sum())
                            add("recall slot -> values of the other kind", l, h, row[other].sum())
                            sharp[l, h, 0] += right > 0.8; sharp[l, h, 1] += 1
                    if it["role"] == "value":
                        add("value -> its own name (2 back)", l, h, row[t - 2])
                        add("value -> its own verb (1 back)", l, h, row[t - 1])
                    if it["role"] == "dot":
                        names = [p for p in range(t) if info[p]["role"] == "name"]
                        add("dot   -> all names so far", l, h, row[names].sum())
                    if it["role"] == "name":
                        same = [p for p in range(t) if info[p].get("name") == it["name"] and info[p].get("sent") != it["sent"]]
                        if same:
                            add("name  -> earlier sentences, same person", l, h, row[same].sum())
                            vals = [p for p in same if info[p]["role"] == "value"]
                            add("name  -> earlier values, same person", l, h, row[vals].sum())
                    add("any   -> <s>", l, h, row[0])
                    add("any   -> itself", l, h, row[t])
            if it["role"] == "value":
                known.setdefault((it["name"], it["rel"]), []).append(t)
    tab = {k: v[..., 0] / np.maximum(v[..., 1], 1) for k, v in acc.items()}
    tab["recall slot: share with > 0.8 on right value"] = sharp[..., 0] / np.maximum(sharp[..., 1], 1)
    return tab


@torch.no_grad()
def ablation_table(model, n=800, seed=11):
    """Mean probability of the right answer at recall / prior slots with parts knocked out."""
    rng = random.Random(seed)
    stories = [tw.sample_story(rng)[: tw.N_CTX + 1] for _ in range(n)]
    L, H = model.cfg["n_layer"], model.cfg["n_head"]
    conds = [("none", {}, ())] + [(f"L{l}H{h}", {l: [h]}, ()) for l in range(L) for h in range(H)] \
        + [(f"MLP{l}", {}, (l,)) for l in range(L)]
    res = {}
    for name, abl, abl_mlp in conds:
        s_rec = s_pri = n_rec = n_pri = 0.0; acc_rec = 0.0; ce = 0.0; nt = 0; kl_verb = 0.0; n_verb = 0
        for st in stories:
            T = min(len(st) - 1, tw.N_CTX)
            ids = torch.tensor([tw.encode(st[:T])])
            lp = F.log_softmax(model(ids, ablate=abl, ablate_mlp=abl_mlp)[0], -1).numpy()
            for t in range(1, T + 1):
                true, kind = tw.next_dist(st[:t])
                ce -= lp[t - 1, tw.STOI[st[t]]]; nt += 1
                if kind == "recall":
                    s_rec += math.exp(lp[t - 1, tw.STOI[st[t]]]); n_rec += 1
                    acc_rec += float(lp[t - 1].argmax() == tw.STOI[st[t]])
                if kind == "prior":
                    fav = max(true, key=true.get)
                    s_pri += math.exp(lp[t - 1, tw.STOI[fav]]); n_pri += 1
                if kind == "verb":
                    kl_verb += sum(p * (math.log(p) - lp[t - 1, tw.STOI[w]]) for w, p in true.items()); n_verb += 1
        res[name] = dict(recall_p=s_rec / n_rec, recall_acc=acc_rec / n_rec, prior_pfav=s_pri / n_pri,
                         ce=ce / nt, verb_kl=kl_verb / n_verb)
    return res


def report(path, out=sys.stdout):
    model, ck = load(path)
    L, H = model.cfg["n_layer"], model.cfg["n_head"]
    print("cfg", model.cfg, "params", model.n_params(), "step", ck["step"], file=out)
    ev = ck["eval"]
    print("eval: ce %.4f floor %.4f" % (ev["_all"]["ce"], ev["_all"]["entropy"]), file=out)
    for k, v in sorted(ev.items()):
        if k != "_all":
            print(f"   {k:8s} n={v['n']:6d} ce={v['ce']:.3f} kl={v['kl']:.4f} acc={v['acc']:.3f}"
                  + (f" p(fav)={v['pfav']:.3f}" if k == "prior" else ""), file=out)
    tab = head_table(model)
    heads = [f"L{l}H{h}" for l in range(L) for h in range(H)]
    print("\nattention mass (mean):".ljust(48) + " ".join(f"{h:>6s}" for h in heads), file=out)
    for k, v in tab.items():
        print(f"  {k:46s}" + " ".join(f"{v[l, h]:6.2f}" for l in range(L) for h in range(H)), file=out)
    print("\nknock-outs:", file=out)
    for k, v in ablation_table(model).items():
        print(f"  {k:6s} recall p={v['recall_p']:.3f} acc={v['recall_acc']:.3f} | prior p(fav)={v['prior_pfav']:.3f}"
              f" | verb kl={v['verb_kl']:.3f} | ce={v['ce']:.3f}", file=out)


if __name__ == "__main__":
    report(sys.argv[1])
