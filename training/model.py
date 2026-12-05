"""
A small GPT-style (decoder-only, pre-LayerNorm) transformer.

With causal=False the same blocks make a BERT-style encoder: no causal mask,
so every token reads every other token (see train_bert.py).

Deliberately plain so that every step can be re-implemented in ~100 lines of
JavaScript and shown on screen:

    x0      = token_embedding[token] + position_embedding[position]
    for each block:
        x   = x + attention(layer_norm(x))      # tokens read from each other
        x   = x + mlp(layer_norm(x))            # each token computes on its own
    logits  = layer_norm(x) @ unembedding
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_mlp: int, causal: bool = True):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.d_head, self.causal = n_head, d_model // n_head, causal
        self.ln1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_model)

    def attention(self, x, cache=None, ablate=(), valid=None):
        B, T, D = x.shape
        H, dh = self.n_head, self.d_head
        h = self.ln1(x)
        split = lambda t: t.view(B, T, H, dh).transpose(1, 2)        # (B, H, T, dh)
        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        scores = q @ k.transpose(-1, -2) / math.sqrt(dh)             # (B, H, T, T)
        if self.causal:
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            scores = scores.masked_fill(future, float("-inf"))       # causal mask
        if valid is not None:                                        # padding is never read
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        att = scores.softmax(-1)
        z = att @ v                                                  # (B, H, T, dh)
        if ablate:
            keep = torch.ones(H, device=x.device)
            for hd in ablate:
                keep[hd] = 0.0
            z = z * keep.view(1, H, 1, 1)
        out = self.o(z.transpose(1, 2).reshape(B, T, D))
        if cache is not None:
            cache.update(q=q, k=k, v=v, scores=scores, att=att, z=z)
        return out

    def mlp(self, x, cache=None):
        pre = self.fc1(self.ln2(x))
        act = F.gelu(pre, approximate="tanh")
        if cache is not None:
            cache.update(mlp_pre=pre, mlp_act=act)
        return self.fc2(act)

    def forward(self, x, cache=None, ablate=(), ablate_mlp=False, valid=None):
        a = self.attention(x, cache, ablate, valid)
        x = x + a
        m = self.mlp(x, cache)
        if ablate_mlp:
            m = torch.zeros_like(m)
        if cache is not None:
            cache.update(attn_out=a, mlp_out=m)
        return x + m


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, n_ctx: int, d_model=48, n_layer=2, n_head=2, d_mlp=None, tie=False, causal=True):
        super().__init__()
        d_mlp = d_mlp or 4 * d_model
        self.cfg = dict(vocab=vocab, n_ctx=n_ctx, d_model=d_model, n_layer=n_layer,
                        n_head=n_head, d_mlp=d_mlp, tie=tie, causal=causal)
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(n_ctx, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head, d_mlp, causal) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab, bias=False)
        self.apply(self._init)
        if tie:   # GPT-2 style: one table serves as embedding and as unembedding
            self.unembed.weight = self.tok.weight
        for b in self.blocks:   # GPT-2 style: shrink what is written into the residual stream
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * n_layer))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, cache=None, ablate=None, ablate_mlp=(), valid=None):
        """idx: (B, T) token ids -> logits (B, T, vocab).

        cache      : optional list that receives one dict of intermediates per block
        ablate     : {layer: [heads]} whose output is zeroed
        ablate_mlp : layers whose MLP output is zeroed
        """
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        if cache is not None:
            cache.append(dict(embed=x))
        for l, blk in enumerate(self.blocks):
            c = {} if cache is not None else None
            x = blk(x, c, (ablate or {}).get(l, ()), l in ablate_mlp, valid)
            if c is not None:
                c["resid"] = x
                cache.append(c)
        return self.unembed(self.ln_f(x))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())   # a tied table is counted once
