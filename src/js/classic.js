/* ---------------------------------------------------------------------------
   Three older methods, small enough to work by hand: n-gram language models,
   tf-idf, and word2vec's skip-gram with negative sampling. This file is the
   arithmetic behind the worksheets of the section "Before the transformer"
   and their practice tasks. Nothing in here touches the page, so the tests
   can load it in Node.

   The formulas are those of Jurafsky & Martin, Speech and Language Processing
   (3rd ed. draft of August 2026), chapters 3, 5 and 11.
--------------------------------------------------------------------------- */
const Classic = (() => {
  'use strict';
  const P = typeof Paper !== 'undefined' ? Paper : require('./paper.js');
  const sum = (a) => a.reduce((s, x) => s + x, 0);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

  // ================================================================ n-grams
  const words = (line) => line.trim().split(/\s+/).filter(Boolean);
  /** Lines of text to sentences of tokens. Empty lines are dropped. */
  const sentences = (text) => text.split(/\n/).map(words).filter((s) => s.length);
  /** Every run of n tokens in a sentence, with <s> in front and </s> behind (for n > 1). */
  function ngrams(tokens, n) {
    const seq = n > 1 ? ['<s>', ...tokens, '</s>'] : tokens.slice();
    const out = [];
    for (let i = 0; i + n <= seq.length; i++) out.push(seq.slice(i, i + n));
    return out;
  }
  /** Counts of a bigram model. prevs: everything that can come first; nexts: everything that can come next (the vocabulary V). */
  function bigrams(sents) {
    const count = new Map(), ctx = new Map(), prevs = ['<s>'], nexts = [];
    const add = (list, w) => { if (!list.includes(w)) list.push(w); };
    for (const s of sents) for (const w of s) { add(prevs, w); add(nexts, w); }
    nexts.push('</s>');
    for (const s of sents) {
      const seq = ['<s>', ...s, '</s>'];
      for (let i = 0; i + 1 < seq.length; i++) {
        const key = seq[i] + ' ' + seq[i + 1];
        count.set(key, (count.get(key) || 0) + 1);
        ctx.set(seq[i], (ctx.get(seq[i]) || 0) + 1);
      }
    }
    return { count, ctx, prevs, nexts, V: nexts.length, c: (a, b) => count.get(a + ' ' + b) || 0, C: (a) => ctx.get(a) || 0 };
  }
  /** P(next | prev). k = 0: plain counts. k = 1: add-one smoothing. */
  function pBigram(m, prev, next, k = 0) {
    const c = m.c(prev, next), C = m.C(prev);
    if (k) return (c + k) / (C + k * m.V);
    return C ? c / C : 0;
  }
  /** The chain of bigram probabilities of one sentence, their product and the perplexity. */
  function sentenceProb(m, tokens, k = 0) {
    const seq = ['<s>', ...tokens, '</s>'], steps = [];
    let p = 1;
    for (let i = 0; i + 1 < seq.length; i++) {
      const known = i + 1 === seq.length - 1 || m.nexts.includes(seq[i + 1]);
      const q = known ? pBigram(m, seq[i], seq[i + 1], k) : 0;
      steps.push({ prev: seq[i], next: seq[i + 1], c: m.c(seq[i], seq[i + 1]), C: m.C(seq[i]), p: q, known });
      p *= q;
    }
    const N = seq.length - 1;                    // </s> is predicted and counts; <s> is not
    return { steps, p, N, pp: p > 0 ? Math.pow(p, -1 / N) : Infinity };
  }

  // ================================================================= tf-idf
  /** Lower case, punctuation off: "Sweet sweet nurse! Love?" -> sweet sweet nurse love */
  const terms = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/).filter(Boolean);
  const tfOf = (count, mode) => (count <= 0 ? 0 : mode === 'raw' ? count : 1 + Math.log10(count));
  /** docs: arrays of terms. mode: 'log' (1 + log10 count, the textbook's) or 'raw' (the count itself). */
  function tfidf(docs, query, mode = 'log') {
    const vocab = [];
    for (const d of docs) for (const t of d) if (!vocab.includes(t)) vocab.push(t);
    const N = docs.length;
    const count = vocab.map((t) => docs.map((d) => d.filter((x) => x === t).length));
    const qcount = vocab.map((t) => query.filter((x) => x === t).length);
    const df = count.map((row) => row.filter((c) => c > 0).length);
    const idf = df.map((n) => Math.log10(N / n));
    const tf = count.map((row) => row.map((c) => tfOf(c, mode)));
    const qtf = qcount.map((c) => tfOf(c, mode));
    const w = tf.map((row, i) => row.map((x) => x * idf[i]));
    const qw = qtf.map((x, i) => x * idf[i]);
    const col = (j) => w.map((row) => row[j]);
    const len = (v) => Math.sqrt(dot(v, v));
    const cos = docs.map((_, j) => { const d = col(j), a = len(qw), b = len(d); return a && b ? dot(qw, d) / (a * b) : 0; });
    return { vocab, N, count, qcount, df, idf, tf, qtf, w, qw, col, len, cos, unknown: query.filter((t) => !vocab.includes(t)) };
  }

  // ============================================== skip-gram, negative sampling
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  /** Every (target position, context position) pair with a window of L tokens to each side. */
  function pairs(n, L) {
    const out = [];
    for (let t = 0; t < n; t++) for (let c = Math.max(0, t - L); c <= Math.min(n - 1, t + L); c++) if (c !== t) out.push([t, c]);
    return out;
  }
  /** Loss of one positive pair and its negatives: −ln σ(c_pos·w) − Σ ln σ(−c_neg·w) */
  const sgnsLoss = (w, cpos, cnegs) => -Math.log(sigmoid(dot(cpos, w))) - sum(cnegs.map((c) => Math.log(sigmoid(-dot(c, w)))));
  /** One step of gradient descent on that loss. Returns new vectors; the old ones are left alone. */
  function sgnsStep(w, cpos, cnegs, lr) {
    const gp = sigmoid(dot(cpos, w)) - 1, gn = cnegs.map((c) => sigmoid(dot(c, w)));
    const w2 = w.map((x, i) => x - lr * (gp * cpos[i] + sum(cnegs.map((c, j) => gn[j] * c[i]))));
    return { w: w2, cpos: cpos.map((x, i) => x - lr * gp * w[i]), cnegs: cnegs.map((c, j) => c.map((x, i) => x - lr * gn[j] * w[i])) };
  }
  /** How noise words are drawn: in proportion to count^alpha (alpha = 0.75 lifts rare words a little). */
  function noise(counts, alpha = 0.75) { const a = counts.map((c) => Math.pow(c, alpha)), t = sum(a); return a.map((x) => x / t); }

  // ------------------------------------------------- a whole small word2vec
  const TOY = {
    names: ['Kari', 'Ola', 'Nora', 'Lars', 'Ida', 'Emil'], drinks: ['tea', 'coffee', 'milk', 'juice', 'water', 'cocoa'],
    animals: ['hens', 'goats', 'sheep', 'bees', 'ducks', 'pigs'], verbs: ['likes', 'orders', 'keeps', 'feeds'],
  };
  TOY.vocab = [...TOY.names, ...TOY.verbs, ...TOY.drinks, ...TOY.animals];
  TOY.group = (w) => (TOY.names.includes(w) ? 'name' : TOY.verbs.includes(w) ? 'verb' : TOY.drinks.includes(w) ? 'drink' : 'animal');
  /** n three-word sentences of the toy language, as word indices: name, verb, drink or animal. */
  function toyCorpus(n, r) {
    const id = (w) => TOY.vocab.indexOf(w), out = [];
    for (let i = 0; i < n; i++) {
      const drink = r() < 0.5;
      out.push([id(P.pick(r, TOY.names)), id(P.pick(r, drink ? ['likes', 'orders'] : ['keeps', 'feeds'])), id(P.pick(r, drink ? TOY.drinks : TOY.animals))]);
    }
    return out;
  }
  function w2vInit(V, r, d = 2) {
    const mk = () => Array.from({ length: V }, () => Array.from({ length: d }, () => (r() - 0.5) * 0.6));
    return { W: mk(), C: mk(), seen: 0, loss: 0 };
  }
  /** Train on `count` positive pairs drawn from the corpus, each with k noise words. Changes the model in place. */
  function w2vTrain(m, corpus, r, o) {
    const { L = 2, k = 3, lr = 0.05, count = 200, cum } = o;
    let total = 0;
    for (let n = 0; n < count; n++) {
      const s = corpus[Math.floor(r() * corpus.length)], t = Math.floor(r() * s.length);
      let c = t;
      while (c === t) c = Math.max(0, Math.min(s.length - 1, t + Math.floor(r() * (2 * L + 1)) - L));
      const negs = [];
      while (negs.length < k) { const x = r(); let j = 0; while (cum[j] < x) j++; if (j !== s[c] && j !== s[t]) negs.push(j); }
      const w = m.W[s[t]], cp = m.C[s[c]], cn = negs.map((j) => m.C[j]);
      total += sgnsLoss(w, cp, cn);
      const u = sgnsStep(w, cp, cn, lr);
      m.W[s[t]] = u.w; m.C[s[c]] = u.cpos; negs.forEach((j, i) => { m.C[j] = u.cnegs[i]; });
    }
    m.seen += count;
    m.loss = total / count;
    return m;
  }
  /** Cumulative noise distribution for a corpus of word indices. */
  function noiseCum(corpus, V) {
    const counts = new Array(V).fill(0);
    for (const s of corpus) for (const w of s) counts[w]++;
    let acc = 0;
    return noise(counts).map((p) => (acc += p));
  }
  const cosine = (a, b) => { const la = Math.sqrt(dot(a, a)), lb = Math.sqrt(dot(b, b)); return la && lb ? dot(a, b) / (la * lb) : 0; };
  /** The other words, nearest first, by cosine similarity of their vectors. */
  const nearest = (vecs, i) => vecs.map((v, j) => [j, cosine(vecs[i], v)]).filter((x) => x[0] !== i).sort((a, b) => b[1] - a[1]);

  return { words, sentences, ngrams, bigrams, pBigram, sentenceProb, terms, tfOf, tfidf, sigmoid, pairs, sgnsLoss, sgnsStep, noise, TOY, toyCorpus, w2vInit, w2vTrain, noiseCum, cosine, nearest, dot, sum };
})();
if (typeof module !== 'undefined') module.exports = Classic;
