/* ---------------------------------------------------------------------------
   The transformer, in plain JavaScript.

   This is the same model that training/model.py defines in PyTorch. It runs the
   forward pass for one prompt and keeps every intermediate value, so the page
   can draw them. Nothing here is specific to the page's layout.

       x0     = tok[token] + pos[position]
       block: x = x + attention(layerNorm(x));  x = x + mlp(layerNorm(x))
       logits = layerNorm(x) · unembed
--------------------------------------------------------------------------- */
const TModel = (() => {
  'use strict';

  const b64ToBytes = (b64) => {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  };

  function unpackTensor(t) {
    const bytes = b64ToBytes(t.f32 || t.q8);
    let data;
    if (t.f32) {
      data = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    } else {
      data = new Float32Array(bytes.length);
      const s = (t.hi - t.lo) / 255;
      for (let i = 0; i < bytes.length; i++) data[i] = t.lo + bytes[i] * s;
    }
    return { shape: t.shape, data };
  }

  /** Build a ready-to-run model from one checkpoint of the weights pack. */
  function load(pack, index) {
    const ck = pack.checkpoints[index == null ? pack.checkpoints.length - 1 : index];
    const W = {};
    for (const k in ck.tensors) W[k] = unpackTensor(ck.tensors[k]);
    const cfg = pack.cfg;
    return {
      cfg, W, vocab: pack.vocab, step: ck.step, meta: ck,
      V: cfg.vocab, D: cfg.d_model, L: cfg.n_layer, H: cfg.n_head,
      dh: cfg.d_model / cfg.n_head, Dm: cfg.d_mlp, N: cfg.n_ctx,
    };
  }

  // y = W x, with W stored row-major as [rows x cols]
  function matVec(W, x, rows, cols, rowOffset = 0, nRows = rows) {
    const y = new Float64Array(nRows);
    const d = W.data;
    for (let r = 0; r < nRows; r++) {
      let s = 0;
      const o = (r + rowOffset) * cols;
      for (let c = 0; c < cols; c++) s += d[o + c] * x[c];
      y[r] = s;
    }
    return y;
  }

  function layerNorm(x, g, b) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (x[i] - mean) * (x[i] - mean);
    const std = Math.sqrt(v / n + 1e-5);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = ((x[i] - mean) / std) * g.data[i] + b.data[i];
    return { y, mean, std };
  }

  const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

  function softmax(z, temperature = 1) {
    let m = -Infinity;
    for (let i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
    const p = new Float64Array(z.length);
    let s = 0;
    for (let i = 0; i < z.length; i++) {
      p[i] = z[i] === -Infinity ? 0 : Math.exp((z[i] - m) / temperature);
      s += p[i];
    }
    for (let i = 0; i < z.length; i++) p[i] /= s;
    return p;
  }

  const add = (a, b) => { const y = new Float64Array(a.length); for (let i = 0; i < a.length; i++) y[i] = a[i] + b[i]; return y; };

  /**
   * Run the model on a list of token ids and return every intermediate value.
   *
   * opts.ablateHeads : Set of "layer.head" strings whose output is zeroed
   * opts.ablateAt    : { "layer.head": Set of positions } zero a head at some positions only
   * opts.ablateMlps  : Set of layer indices whose MLP output is zeroed
   * opts.noPos       : leave out the position embedding (to show why it is needed)
   */
  function forward(m, ids, opts = {}) {
    const { W, D, L, H, dh, Dm, V } = m;
    const T = ids.length;
    const abH = opts.ablateHeads || new Set();
    const abM = opts.ablateMlps || new Set();
    const abAt = opts.ablateAt || {};
    const tr = { ids: ids.slice(), T, layers: [], stages: [] };

    // ---- embedding
    tr.tokEmb = []; tr.posEmb = []; let x = [];
    for (let t = 0; t < T; t++) {
      const te = Float64Array.from(W.tok.data.subarray(ids[t] * D, ids[t] * D + D));
      const pe = opts.noPos ? new Float64Array(D) : Float64Array.from(W.pos.data.subarray(t * D, t * D + D));
      tr.tokEmb.push(te); tr.posEmb.push(pe); x.push(add(te, pe));
    }
    tr.x0 = x;
    tr.stages.push({ key: 'embed', label: 'embedding', x });

    // ---- blocks
    const scale = 1 / Math.sqrt(dh);
    for (let l = 0; l < L; l++) {
      const P = (n) => W[`b${l}_${n}`];
      const ly = { xin: x, ln1: [], q: [], k: [], v: [], scores: [], att: [], z: [], headOut: [], attnOut: [], xmid: [], ln2: [], mlpPre: [], mlpAct: [], mlpOut: [], xout: [] };
      for (let t = 0; t < T; t++) ly.ln1.push(layerNorm(x[t], P('ln1_g'), P('ln1_b')).y);
      for (let h = 0; h < H; h++) {
        const q = [], k = [], v = [];
        for (let t = 0; t < T; t++) {
          q.push(matVec(P('Wq'), ly.ln1[t], D, D, h * dh, dh));
          k.push(matVec(P('Wk'), ly.ln1[t], D, D, h * dh, dh));
          v.push(matVec(P('Wv'), ly.ln1[t], D, D, h * dh, dh));
        }
        const scores = [], att = [], z = [], hout = [];
        for (let i = 0; i < T; i++) {
          const s = new Float64Array(T).fill(-Infinity);      // future positions stay masked
          const last = m.cfg.causal === false ? T - 1 : i;    // an encoder (BERT) has no causal mask: every token reads every token
          for (let j = 0; j <= last; j++) {
            let dot = 0;
            for (let c = 0; c < dh; c++) dot += q[i][c] * k[j][c];
            s[j] = dot * scale;
          }
          const a = softmax(s);
          const zi = new Float64Array(dh);
          for (let j = 0; j <= last; j++) for (let c = 0; c < dh; c++) zi[c] += a[j] * v[j][c];
          // this head's slice of W_O maps its dh numbers back into the D-wide stream
          const o = new Float64Array(D);
          const wo = P('Wo').data;
          for (let r = 0; r < D; r++) {
            let acc = 0;
            for (let c = 0; c < dh; c++) acc += wo[r * D + h * dh + c] * zi[c];
            o[r] = acc;
          }
          scores.push(s); att.push(a); z.push(zi); hout.push(o);
        }
        ly.q.push(q); ly.k.push(k); ly.v.push(v); ly.scores.push(scores); ly.att.push(att); ly.z.push(z); ly.headOut.push(hout);
      }
      const xmid = [];
      for (let t = 0; t < T; t++) {
        const a = new Float64Array(D);
        for (let h = 0; h < H; h++) {
          const key = `${l}.${h}`;
          if (abH.has(key) || (abAt[key] && abAt[key].has(t))) continue;
          for (let c = 0; c < D; c++) a[c] += ly.headOut[h][t][c];
        }
        ly.attnOut.push(a);
        xmid.push(add(x[t], a));
      }
      ly.xmid = xmid;
      tr.stages.push({ key: `attn${l}`, label: `after attention ${l + 1}`, x: xmid });
      const xout = [];
      for (let t = 0; t < T; t++) {
        const n2 = layerNorm(xmid[t], P('ln2_g'), P('ln2_b')).y;
        const pre = matVec(P('fc1_w'), n2, Dm, D);
        const act = new Float64Array(Dm);
        for (let c = 0; c < Dm; c++) { pre[c] += P('fc1_b').data[c]; act[c] = gelu(pre[c]); }
        const out = matVec(P('fc2_w'), act, D, Dm);
        for (let c = 0; c < D; c++) out[c] = abM.has(l) ? 0 : out[c] + P('fc2_b').data[c];
        ly.ln2.push(n2); ly.mlpPre.push(pre); ly.mlpAct.push(act); ly.mlpOut.push(out);
        xout.push(add(xmid[t], out));
      }
      ly.xout = xout;
      tr.stages.push({ key: `mlp${l}`, label: `after MLP ${l + 1}`, x: xout });
      tr.layers.push(ly);
      x = xout;
    }

    // ---- read-out
    tr.xfinal = x; tr.lnf = []; tr.logits = []; tr.probs = [];
    tr.lnfStats = [];
    for (let t = 0; t < T; t++) {
      const n = layerNorm(x[t], W.lnf_g, W.lnf_b);
      const lg = matVec(W.unembed, n.y, V, D);
      tr.lnf.push(n.y); tr.lnfStats.push(n); tr.logits.push(lg); tr.probs.push(softmax(lg));
    }
    return tr;
  }

  /**
   * The same model, one token at a time, for writing text quickly.
   *
   * A token never reads later tokens, so nothing computed for earlier positions
   * changes when a token is added. The stepper keeps the keys and values of the
   * tokens so far and only computes the new column. (Language-model servers do
   * the same; it is called key-value caching.)
   *
   *   const s = stepper(model);  s.push(id) -> { logits, probs } for the next token
   */
  function stepper(m, opts = {}) {
    const { W, D, L, H, dh, Dm, V } = m;
    const abH = opts.ablateHeads || new Set();
    const abM = opts.ablateMlps || new Set();
    const keys = [], vals = [];
    for (let l = 0; l < L; l++) { keys.push([]); vals.push([]); for (let h = 0; h < H; h++) { keys[l].push([]); vals[l].push([]); } }
    const scale = 1 / Math.sqrt(dh);
    let t = 0;
    return {
      get length() { return t; },
      push(id) {
        const x = new Float64Array(D);
        for (let c = 0; c < D; c++) x[c] = W.tok.data[id * D + c] + W.pos.data[t * D + c];
        for (let l = 0; l < L; l++) {
          const P = (n) => W[`b${l}_${n}`];
          const n1 = layerNorm(x, P('ln1_g'), P('ln1_b')).y;
          const a = new Float64Array(D);
          for (let h = 0; h < H; h++) {
            const q = matVec(P('Wq'), n1, D, D, h * dh, dh);
            keys[l][h].push(matVec(P('Wk'), n1, D, D, h * dh, dh));
            vals[l][h].push(matVec(P('Wv'), n1, D, D, h * dh, dh));
            if (abH.has(`${l}.${h}`)) continue;
            const s = new Float64Array(t + 1);
            for (let j = 0; j <= t; j++) { const kj = keys[l][h][j]; let dot = 0; for (let c = 0; c < dh; c++) dot += q[c] * kj[c]; s[j] = dot * scale; }
            const w = softmax(s);
            const z = new Float64Array(dh);
            for (let j = 0; j <= t; j++) { const vj = vals[l][h][j]; for (let c = 0; c < dh; c++) z[c] += w[j] * vj[c]; }
            const wo = P('Wo').data;
            for (let r = 0; r < D; r++) { let acc = 0; for (let c = 0; c < dh; c++) acc += wo[r * D + h * dh + c] * z[c]; a[r] += acc; }
          }
          for (let c = 0; c < D; c++) x[c] += a[c];
          if (!abM.has(l)) {
            const n2 = layerNorm(x, P('ln2_g'), P('ln2_b')).y;
            const hid = matVec(P('fc1_w'), n2, Dm, D);
            for (let c = 0; c < Dm; c++) hid[c] = gelu(hid[c] + P('fc1_b').data[c]);
            const out = matVec(P('fc2_w'), hid, D, Dm);
            for (let c = 0; c < D; c++) x[c] += out[c] + P('fc2_b').data[c];
          }
        }
        t++;
        const logits = matVec(W.unembed, layerNorm(x, W.lnf_g, W.lnf_b).y, V, D);
        return { logits, probs: softmax(logits) };
      },
    };
  }

  /** "Logit lens": what would the model predict if we read out the stream at this stage? */
  function lens(m, x) {
    const n = layerNorm(x, m.W.lnf_g, m.W.lnf_b);
    const lg = matVec(m.W.unembed, n.y, m.V, m.D);
    return { logits: lg, probs: softmax(lg) };
  }

  /**
   * How much did one component (a head, an MLP, the embedding) push each
   * token's logit up or down at position t?  The final layer norm is a fixed
   * rescaling once the full stream is known, so the split is exact: the
   * contributions of all components plus a constant add up to the logits.
   */
  function directEffect(m, tr, t, vec) {
    const { D, V, W } = m;
    let mean = 0;
    for (let i = 0; i < D; i++) mean += vec[i];
    mean /= D;
    const std = tr.lnfStats[t].std;
    const y = new Float64Array(D);
    for (let i = 0; i < D; i++) y[i] = ((vec[i] - mean) / std) * W.lnf_g.data[i];
    return matVec(W.unembed, y, V, D);
  }

  return { load, forward, stepper, lens, directEffect, softmax, layerNorm, gelu, matVec };
})();
if (typeof module !== 'undefined') module.exports = TModel;
