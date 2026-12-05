// The older methods (n-grams, tf-idf, skip-gram, word2vec) and the tiny BERT, checked against the textbook's
// own worked numbers, against calculations written a second time here, and against the PyTorch model.
//   node tests/classic.js
const fs = require('fs'), path = require('path');
const C = require('../src/js/classic.js'), P = require('../src/js/paper.js'), TModel = require('../src/js/model.js'), World = require('../src/js/world.js');
let failed = 0, passed = 0;
function ok(text, cond, detail) { if (cond) passed++; else failed++; console.log((cond ? '  ok   ' : '  FAIL ') + text + (detail ? '   [' + detail + ']' : '')); }
const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;
const r3 = (x) => Math.round(x * 1000) / 1000;

console.log('n-grams');
{
  // Jurafsky & Martin, chapter 3: the three sentences, and the probabilities the book lists for them
  const m = C.bigrams(C.sentences('I am Sam\nSam I am\nI do not like green eggs and ham'));
  ok('textbook: P(I|<s>) = 2/3, P(am|I) = 2/3, P(</s>|Sam) = 1/2, P(Sam|am) = 1/2, P(do|I) = 1/3',
    near(C.pBigram(m, '<s>', 'I'), 2 / 3) && near(C.pBigram(m, 'I', 'am'), 2 / 3) && near(C.pBigram(m, 'Sam', '</s>'), 0.5) && near(C.pBigram(m, 'am', 'Sam'), 0.5) && near(C.pBigram(m, 'I', 'do'), 1 / 3));
  const t = C.bigrams(C.sentences('Kari likes milk\nKari likes tea\nOla likes milk\nOla keeps hens'));
  ok('toy corpus: 8 tokens can come next, every row adds up to 1', t.V === 8 && t.prevs.every((p) => near(t.nexts.reduce((s, w) => s + C.pBigram(t, p, w), 0), 1)));
  ok('with add-one, every row still adds up to 1 and nothing is 0', t.prevs.every((p) => near(t.nexts.reduce((s, w) => s + C.pBigram(t, p, w, 1), 0), 1)) && t.prevs.every((p) => t.nexts.every((w) => C.pBigram(t, p, w, 1) > 0)));
  const s = C.sentenceProb(t, C.words('Ola likes tea'));
  ok('"Ola likes tea": 0.5 · 0.5 · 1/3 · 1 = 0.0833, perplexity 1.86 over 4 tokens', near(s.p, 0.5 * 0.5 / 3) && s.N === 4 && r3(s.pp) === 1.861, s.p + ' ' + s.pp);
  const u = C.sentenceProb(t, C.words('Kari keeps hens'));
  ok('an unseen bigram gives probability 0 and infinite perplexity', u.p === 0 && u.pp === Infinity);
  const v = C.sentenceProb(t, C.words('Kari keeps hens'), 1);
  ok('add-one: (2+1)/(4+8) · (0+1)/(2+8) · (1+1)/(1+8) · (1+1)/(1+8)', near(v.p, (3 / 12) * (1 / 10) * (2 / 9) * (2 / 9)), String(v.p));
  ok('n-grams of a 3-word sentence: 3 unigrams, 4 bigrams, 3 trigrams', C.ngrams(['a', 'b', 'c'], 1).length === 3 && C.ngrams(['a', 'b', 'c'], 2).length === 4 && C.ngrams(['a', 'b', 'c'], 3).length === 3);
}
console.log('tf-idf');
{
  // Jurafsky & Martin, chapter 11: query "sweet love" against four tiny documents
  const docs = ['Sweet sweet nurse! Love?', 'Sweet sorrow', 'How sweet is love?', 'Nurse!'].map(C.terms), r = C.tfidf(docs, C.terms('sweet love'));
  const i = (w) => r.vocab.indexOf(w);
  ok('textbook: idf of sweet 0.125 and of love 0.301', r3(r.idf[i('sweet')]) === 0.125 && r3(r.idf[i('love')]) === 0.301);
  ok('textbook: |q| = 0.326, |d1| = 0.456, |d2| = 0.615', r3(r.len(r.qw)) === 0.326 && r3(r.len(r.col(0))) === 0.456 && r3(r.len(r.col(1))) === 0.615);
  ok('textbook: cosine with d1 = 0.747 and with d2 = 0.0779', r3(r.cos[0]) === 0.747 && Math.round(r.cos[1] * 1e4) / 1e4 === 0.0779, r.cos.join(' '));
  const d = ['Kari likes milk and Kari orders milk', 'Kari keeps goats and hens', 'Ola likes juice and Ola keeps hens', 'Emil likes water and tea'].map(C.terms), q = C.tfidf(d, C.terms('Kari keeps'));
  ok('the page’s example: "and" is in every document and gets idf 0', q.idf[q.vocab.indexOf('and')] === 0);
  ok('the page’s example ranks d2 first, then d1, d3, and d4 at 0', q.cos[1] > q.cos[0] && q.cos[0] > q.cos[2] && q.cos[2] > 0 && q.cos[3] === 0, q.cos.map(r3).join(' '));
  ok('with tf as the raw count the ranking is the same', (() => { const x = C.tfidf(d, C.terms('Kari keeps'), 'raw'); return x.cos[1] > x.cos[0] && x.cos[0] > x.cos[2] && x.tf[x.vocab.indexOf('kari')][0] === 2; })());
  ok('a query word that is in no document is reported and matches nothing', C.tfidf(d, C.terms('zebra')).unknown.join() === 'zebra' && C.tfidf(d, C.terms('zebra')).cos.every((x) => x === 0));
}
console.log('skip-gram with negative sampling');
{
  ok('pairs: 7 words give 12, 22 and 30 pairs for windows of 1, 2 and 3', C.pairs(7, 1).length === 12 && C.pairs(7, 2).length === 22 && C.pairs(7, 3).length === 30);
  const w = [1, 0.5], cp = [0.5, 1], cn = [[1, -0.5], [-1, 1]];
  ok('the worksheet’s example: loss 1.924, and 1.511 after one step with learning rate 0.5', r3(C.sgnsLoss(w, cp, cn)) === 1.924 && r3((() => { const u = C.sgnsStep(w, cp, cn, 0.5); return C.sgnsLoss(u.w, u.cpos, u.cnegs); })()) === 1.511);
  // the update must be the gradient of the loss: compare with differences taken numerically
  const r = P.rng(8); let worst = 0, up = 0;
  for (let n = 0; n < 300; n++) {
    const rv = () => [(r() - 0.5) * 3, (r() - 0.5) * 3], a = rv(), b = rv(), c = [rv(), rv()], h = 1e-6, lr = 1e-3;
    const u = C.sgnsStep(a, b, c, lr), base = C.sgnsLoss(a, b, c);
    for (let i = 0; i < 2; i++) {
      const bump = (v) => v.map((x, k) => (k === i ? x + h : x));
      worst = Math.max(worst, Math.abs((C.sgnsLoss(bump(a), b, c) - base) / h - (a[i] - u.w[i]) / lr), Math.abs((C.sgnsLoss(a, bump(b), c) - base) / h - (b[i] - u.cpos[i]) / lr),
        Math.abs((C.sgnsLoss(a, b, [bump(c[0]), c[1]]) - base) / h - (c[0][i] - u.cnegs[0][i]) / lr));
    }
    if (C.sgnsLoss(u.w, u.cpos, u.cnegs) > base) up++;
  }
  ok('the update equations are the gradient of the loss (300 random cases)', worst < 1e-4, 'largest difference ' + worst.toExponential(2));
  ok('a small step never raises the loss', up === 0);
  const nz = C.noise([2, 1, 1, 1, 1, 1]);
  ok('noise words: count^0.75 lowers the share of the frequent word (0.286 to 0.252)', near(nz.reduce((s, x) => s + x, 0), 1) && r3(nz[0]) === 0.252);
}
console.log('word2vec in the page');
{
  const V = C.TOY.vocab.length, grp = (w) => { const g = C.TOY.group(w); return g === 'verb' ? (w === 'likes' || w === 'orders' ? 'v1' : 'v2') : g; };
  let pure = 0, clean = 0, first = null;
  for (let seed = 1; seed <= 40; seed++) {
    const r = P.rng(seed), corpus = C.toyCorpus(600, r), cum = C.noiseCum(corpus, V), m = C.w2vInit(V, r);
    for (let i = 0; i < 400; i++) C.w2vTrain(m, corpus, r, { L: 1, k: 2, lr: 0.2 * (1 - 0.9 * i / 400), count: 200, cum });
    let p = 0, inMin = 1, outMax = -1;
    for (let i = 0; i < V; i++) { if (C.TOY.group(C.TOY.vocab[C.nearest(m.W, i)[0][0]]) === C.TOY.group(C.TOY.vocab[i])) p++;
      for (let j = i + 1; j < V; j++) { const cs = C.cosine(m.W[i], m.W[j]); if (grp(C.TOY.vocab[i]) === grp(C.TOY.vocab[j])) inMin = Math.min(inMin, cs); else outMax = Math.max(outMax, cs); } }
    if (p === V) pure++;
    if (inMin > outMax) clean++;
    if (seed === 1) first = { p, gap: inMin - outMax, loss: m.loss };
  }
  ok('the starting numbers the page opens with: every word’s nearest neighbour is of its own kind, and the five groups are apart', first.p === V && first.gap > 0, JSON.stringify(first));
  ok('other starting numbers: nearest neighbour of the same kind for all 22 words in at least 36 of 40 runs', pure >= 36, pure + ' of 40');
  ok('other starting numbers: the five groups fully apart in at least 34 of 40 runs', clean >= 34, clean + ' of 40');
}
console.log('BERT');
{
  const gp = JSON.parse(fs.readFileSync(path.join(__dirname, '../src/weights.json'), 'utf8')), bp = JSON.parse(fs.readFileSync(path.join(__dirname, '../src/bert.json'), 'utf8'));
  const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'parity_bert.json'), 'utf8'));
  World.init(gp);
  const bert = TModel.load(bp), gpt = TModel.load(gp), bs = {}, gs = {};
  bp.vocab.forEach((w, i) => { bs[w] = i; }); gp.vocab.forEach((w, i) => { gs[w] = i; });
  let worst = 0, wa = 0;
  for (const c of ref.cases) { const ids = c.shown.map((w) => bs[w]), tr = TModel.forward(bert, ids);
    for (let t = 0; t < ids.length; t++) for (let v = 0; v < bert.V; v++) worst = Math.max(worst, Math.abs(tr.logits[t][v] - c.logits[t][v]));
    for (let l = 0; l < bert.L; l++) for (let h = 0; h < bert.H; h++) for (let i = 0; i < ids.length; i++) for (let j = 0; j < ids.length; j++) wa = Math.max(wa, Math.abs(tr.layers[l].att[h][i][j] - c.att[l][h][i][j])); }
  ok('the JavaScript BERT gives the PyTorch model’s numbers', worst < 1e-3 && wa < 1e-4, 'logits ' + worst.toExponential(2) + ', attention ' + wa.toExponential(2));
  ok('it has no causal mask and the decoder has one', bp.cfg.causal === false && gp.cfg.causal !== false && bp.vocab.length === gp.vocab.length + 1);
  const fill = (text, pos) => { const w = ('<s> ' + text + ' <end>').split(' '), tr = TModel.forward(bert, w.map((x, i) => (i === pos ? bs['[MASK]'] : bs[x]))); return { p: (x) => tr.probs[pos][bs[x]], tr, w }; };
  const dec = (text, pos) => { const w = ('<s> ' + text + ' <end>').split(' ').slice(0, pos), tr = TModel.forward(gpt, w.map((x) => gs[x])); return (x) => tr.probs[pos - 1][gs[x]]; };
  const A = 'Kari likes milk . Ola keeps hens . Kari orders milk .';
  const a = fill(A, 3), d = dec(A, 3);
  ok('answer later: BERT gives milk more than 98%', a.p('milk') > 0.98, String(a.p('milk')));
  ok('answer later: the decoder can only guess, between 14% and 20% for every drink', gp.groups.drinks.every((w) => d(w) > 0.14 && d(w) < 0.2), gp.groups.drinks.map((w) => d(w).toFixed(3)).join(' '));
  ok('answer later: a layer-2 head puts more than 90% of its weight on the later "milk"', Math.max(a.tr.layers[1].att[0][3][11], a.tr.layers[1].att[1][3][11]) > 0.9);
  ok('answer earlier: both models give milk more than 97%', fill(A, 11).p('milk') > 0.97 && dec(A, 11)('milk') > 0.97);
  ok('which verb: BERT says "likes" with more than 85%', fill('Kari likes milk . Kari orders milk .', 2).p('likes') > 0.85);
  ok('who: BERT says Kari with more than 90%', fill(A, 1).p('Kari') > 0.9);
  const n = fill('Kari likes milk . Ola keeps hens .', 3);
  ok('nothing to go on: every drink between 14% and 20%', gp.groups.drinks.every((w) => n.p(w) > 0.14 && n.p(w) < 0.2));
  ok('only the weights know: tea between 70% and 90% for "Kari orders [MASK]"', (() => { const x = fill('Kari orders tea . Ola keeps hens .', 3).p('tea'); return x > 0.7 && x < 0.9; })());
  // many fresh stories: hide the one token that another sentence determines
  const r = P.rng(31); let left = [0, 0], right = [0, 0];
  for (let s = 0; s < 400; s++) {
    const words = ['<s>'];
    for (;;) { const an = World.analyse(words), keys = Object.keys(an.dist); let x = r(), w = keys[keys.length - 1]; for (const k of keys) { x -= an.dist[k]; if (x < 0) { w = k; break; } } words.push(w); if (w === '<end>' || words.length >= 32) break; }
    const ns = Math.floor((words.length - 1) / 4), seen = {};
    for (let k = 0; k < ns; k++) {
      const name = words[1 + 4 * k], verb = words[2 + 4 * k], rel = World.REL_OF[verb], key = name + rel, pos = 3 + 4 * k;
      const test = (acc) => { const tr = TModel.forward(bert, words.map((x, i) => (i === pos ? bs['[MASK]'] : bs[x]))); let b = 0; for (let v = 1; v < bert.V; v++) if (tr.probs[pos][v] > tr.probs[pos][b]) b = v; acc[0] += bp.vocab[b] === words[pos]; acc[1]++; };
      if (seen[key]) test(left);
      else { let later = false; for (let j = k + 1; j < ns; j++) if (words[1 + 4 * j] === name && World.REL_OF[words[2 + 4 * j]] === rel) later = true; if (later) test(right); }
      seen[key] = true;
    }
  }
  ok('400 fresh stories, answer in an earlier sentence: restored in more than 99% of ' + left[1] + ' cases', left[1] > 300 && left[0] / left[1] > 0.99, left.join('/'));
  ok('400 fresh stories, answer only in a later sentence: restored in more than 99% of ' + right[1] + ' cases', right[1] > 300 && right[0] / right[1] > 0.99, right.join('/'));
}
console.log('\n' + passed + ' checks hold, ' + failed + ' fail');
process.exit(failed ? 1 : 0);
