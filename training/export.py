"""
Pack trained checkpoints into one JSON file the web page can load.

    python3 training/export.py runs/main --out src/weights.json

The last checkpoint is stored as exact float32. Earlier checkpoints (used only
for the "watch it learn" slider) are stored as 8-bit quantised tensors to keep
the page small.
"""
import argparse, base64, glob, json, os
import numpy as np
import torch

import tinyworld as tw


def tensors(state, cfg):
    """Flatten the PyTorch state dict into the names the JavaScript model uses."""
    g = lambda k: state[k].detach().cpu().numpy().astype(np.float32)
    out = {"tok": g("tok.weight"), "pos": g("pos.weight"),
           "lnf_g": g("ln_f.weight"), "lnf_b": g("ln_f.bias"), "unembed": g("unembed.weight")}
    for l in range(cfg["n_layer"]):
        p = f"blocks.{l}."
        out.update({
            f"b{l}_ln1_g": g(p + "ln1.weight"), f"b{l}_ln1_b": g(p + "ln1.bias"),
            f"b{l}_Wq": g(p + "q.weight"), f"b{l}_Wk": g(p + "k.weight"),
            f"b{l}_Wv": g(p + "v.weight"), f"b{l}_Wo": g(p + "o.weight"),
            f"b{l}_ln2_g": g(p + "ln2.weight"), f"b{l}_ln2_b": g(p + "ln2.bias"),
            f"b{l}_fc1_w": g(p + "fc1.weight"), f"b{l}_fc1_b": g(p + "fc1.bias"),
            f"b{l}_fc2_w": g(p + "fc2.weight"), f"b{l}_fc2_b": g(p + "fc2.bias"),
        })
    return out


def pack(arr, quantise):
    if not quantise:
        return dict(shape=list(arr.shape), f32=base64.b64encode(arr.astype("<f4").tobytes()).decode())
    lo, hi = float(arr.min()), float(arr.max())
    scale = (hi - lo) or 1.0
    q = np.round((arr - lo) / scale * 255).astype(np.uint8)
    return dict(shape=list(arr.shape), q8=base64.b64encode(q.tobytes()).decode(), lo=lo, hi=hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="src/weights.json")
    ap.add_argument("--steps", default="", help="comma-separated checkpoint steps to include (default: all)")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.run, "ckpt_*.pt")))
    want = {int(s) for s in a.steps.split(",") if s}
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    if want:
        cks = [c for c in cks if c["step"] in want]
    log = json.load(open(os.path.join(a.run, "log.json")))
    cfg = cks[-1]["cfg"]

    # loss curve, thinned to ~400 points (mean over each bucket)
    loss = np.array(log["loss"], dtype=np.float64)
    edges = np.unique(np.round(np.geomspace(1, len(loss), 400)).astype(int))
    curve, prev = [], 0
    for e in edges:
        curve.append([int(e), round(float(loss[prev:e].mean()), 4)])
        prev = e

    out = dict(
        cfg=cfg, vocab=tw.VOCAB,
        groups=dict(special=tw.SPECIAL, names=tw.NAMES, verbs=tw.VERBS, drinks=tw.DRINKS, animals=tw.ANIMALS),
        world=dict(fav=tw.FAV, p_fav=tw.P_FAV, min_sent=tw.MIN_SENT, p_end=tw.P_END,
                   w_old=tw.W_OLD, w_new=tw.W_NEW, p_state=tw.P_STATE),
        train=dict(steps=log["args"]["steps"], batch=log["args"]["batch"], lr=log["args"]["lr"],
                   n_train=log["args"]["n_train"], seed=log["args"]["seed"], params=log["params"], curve=curve),
        checkpoints=[],
    )
    for i, c in enumerate(cks):
        last = i == len(cks) - 1
        ev = c["eval"]
        out["checkpoints"].append(dict(
            step=c["step"],
            ce=round(ev["_all"]["ce"], 4), floor=round(ev["_all"]["entropy"], 4),
            recall_acc=round(ev.get("recall", {}).get("acc", 0.0), 4),
            prior_pfav=round(ev.get("prior", {}).get("pfav", 0.0), 4),
            tensors={k: pack(v, quantise=not last) for k, v in tensors(c["state"], cfg).items()},
        ))
    json.dump(out, open(a.out, "w"), separators=(",", ":"))
    print(f"wrote {a.out}: {os.path.getsize(a.out)/1024:.0f} KB, {len(cks)} checkpoints, steps {[c['step'] for c in cks]}")


if __name__ == "__main__":
    main()
