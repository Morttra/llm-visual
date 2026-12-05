"""
Pack the tiny BERT into a JSON file the web page can load.

    python3 training/export_bert.py runs/bert --out src/bert.json
"""
import argparse, json, os
import torch

from export import tensors, pack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="src/bert.json")
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, "bert.pt"), map_location="cpu", weights_only=False)
    log = json.load(open(os.path.join(a.run, "log.json")))
    out = dict(
        cfg=ck["cfg"], vocab=ck["vocab"],
        train=dict(steps=log["args"]["steps"], batch=log["args"]["batch"], n_train=log["args"]["n_train"], seed=log["args"]["seed"], params=log["params"]),
        eval={k: dict(n=v["n"], acc=round(v["acc"], 4), p=round(v["p"], 4)) for k, v in ck["eval"].items()},
        checkpoints=[dict(step=ck["step"], tensors={k: pack(v, quantise=False) for k, v in tensors(ck["state"], ck["cfg"]).items()})],
    )
    json.dump(out, open(a.out, "w"), separators=(",", ":"))
    print(f"wrote {a.out}: {os.path.getsize(a.out)/1024:.0f} KB, {log['params']} weights, eval {out['eval']}")


if __name__ == "__main__":
    main()
