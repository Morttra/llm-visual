// Every statement the page makes about what THIS model does, checked against the model.
// If the weights are ever retrained, this file says which sentences of the page no longer hold.
//   node tests/claims.js
const fs = require('fs');
const path = require('path');
const TModel = require('../src/js/model.js');
const World = require('../src/js/world.js');
const pack = JSON.parse(fs.readFileSync(path.join(__dirname, '../src/weights.json'), 'utf8'));
World.init(pack);
const V = pack.vocab, stoi = World.stoi, G = pack.groups, FAV = pack.world.fav;
const LAST = pack.checkpoints.length - 1;
const models = {};
const model = (i = LAST) => models[i] || (models[i] = TModel.load(pack, i));
const ids = (t) => t.split(' ').map((w) => { if (!(w in stoi)) throw new Error('unknown word ' + w); return stoi[w]; });
function run(text, opts = {}, ck = LAST) {
  const x = ids(text), tr = TModel.forward(model(ck), x, opts), T = x.length;
  const p = tr.probs[T - 1];
  const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
  return { p, tr, T, words: text.split(' '), top: V[order[0]], P: (w) => p[stoi[w]], att: (l, h, i, j) => tr.layers[l].att[h][i][j],
    lensTop: (stage) => { const pr = TModel.lens(model(ck), tr.stages[stage].x[T - 1]).probs; let m = 0; for (let i = 1; i < pr.length; i++) if (pr[i] > pr[m]) m = i; return [V[m], pr[m]]; } };
}
const off = (...keys) => ({ ablateHeads: new Set(keys.filter((k) => k[0] !== 'm')), ablateMlps: new Set(keys.filter((k) => k[0] === 'm').map((k) => +k.slice(1))) });
let failed = 0, passed = 0;
function claim(text, ok, detail) {
  if (ok) passed++; else failed++;
  console.log((ok ? '  ok   ' : '  FAIL ') + text + (detail ? '   [' + detail + ']' : ''));
}
const pc = (x) => (x * 100).toFixed(1) + '%';
const between = (x, a, b) => x >= a && x <= b;

// the page's fixed names for the heads (must match HEADS / LOOKUP / OWNER / HISTORY in figs-attention.js)
const OWNER = [0, 0], HELPER = [0, 1], HISTORY = [1, 0], LOOKUP = [1, 1];
const key = (h) => h[0] + '.' + h[1];
const MAIN = '<s> Kari likes milk . Ola likes juice . Kari orders';

console.log('\nSection 1: the keyboard');
{
  const r = run(MAIN);
  claim('first example: the model is all but certain of "milk"', r.top === 'milk' && r.P('milk') > 0.99, pc(r.P('milk')));
  const f = run('<s> Kari likes');
  const ds = G.drinks.map((d) => f.P(d));
  claim('after "likes" the six drinks are about equally likely (bars are flat)', ds.every((x) => between(x, 0.13, 0.2)) && ds.reduce((a, b) => a + b) > 0.98, ds.map(pc).join(' '));
  let okd = true, oka = true; const dd = [], aa = [];
  for (const n of G.names) { const a = run(`<s> ${n} orders`).P(FAV.drink[n]), b = run(`<s> ${n} feeds`).P(FAV.animal[n]); dd.push(a); aa.push(b); okd = okd && between(a, 0.7, 0.88); oka = oka && between(b, 0.7, 0.88); }
  claim('habit: with nothing stated, each person gets their usual drink about 80% of the time', okd, dd.map(pc).join(' '));
  claim('habit: the same for animals', oka, aa.map(pc).join(' '));
  claim('"Kari usually orders tea"', run('<s> Kari orders').top === 'tea' && FAV.drink.Kari === 'tea');
}

console.log('\nThe model against the true rules, on 300 fresh stories');
{
  let seed = 12345; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const draw = (d) => { let r = rnd(), acc = 0, last; for (const k in d) { acc += d[k]; last = k; if (r < acc) return k; } return last; };
  const stories = [];
  for (let s = 0; s < 300; s++) { const w = ['<s>']; while (w.length < 32 && w[w.length - 1] !== '<end>') w.push(draw(World.analyse(w).dist)); stories.push(w); }
  let tv = 0, n = 0, lookups = 0, right = 0, worst = 0;
  const hs = { ownVerb: 0, ownVal: 0, nOwnVerb: 0, nOwnVal: 0, look: 0, nLook: 0, lookSelf: 0, nSelf: 0, hist: 0, histVerb: 0, nHist: 0, helpKind: 0, helpOther: 0, nHelp: 0, restDot: 0, nRest: 0 };
  for (const w of stories) {
    const x = w.map((t) => stoi[t]).slice(0, 32);
    const tr = TModel.forward(model(), x);
    for (let t = 1; t <= Math.min(w.length - 1, 31); t++) {
      const a = World.analyse(w.slice(0, t));
      if (a.kind === 'done') continue;
      let d = 0; for (let v = 0; v < V.length; v++) d += Math.abs(tr.probs[t - 1][v] - (a.dist[V[v]] || 0));
      tv += d / 2; n++; worst = Math.max(worst, d / 2);
      const i = t - 1;               // the position that makes this prediction
      const role = (i - 1) % 4;      // 0 name, 1 verb, 2 value, 3 full stop
      if (a.kind === 'recall') {
        lookups++; let m = 0; for (let v = 1; v < V.length; v++) if (tr.probs[i][v] > tr.probs[i][m]) m = v; if (V[m] === w[t]) right++;
        hs.look += tr.layers[LOOKUP[0]].att[LOOKUP[1]][i][a.source]; hs.nLook++;
        const rel = a.rel; let kind = 0, other = 0;
        for (let j = 1; j < i; j++) if ((j - 1) % 4 === 2) { const g = World.groupOf(w[j]); if ((g === 'drink') === (rel === 'drink')) kind += tr.layers[HELPER[0]].att[HELPER[1]][i][j]; else other += tr.layers[HELPER[0]].att[HELPER[1]][i][j]; }
        hs.helpKind += kind; hs.helpOther += other; hs.nHelp++;
      }
      if (a.kind === 'prior') { hs.lookSelf += tr.layers[LOOKUP[0]].att[LOOKUP[1]][i][i]; hs.nSelf++; }
      if (i >= 1 && role === 1) { hs.ownVerb += tr.layers[OWNER[0]].att[OWNER[1]][i][i - 1]; hs.nOwnVerb++; if (i >= 5) { hs.restDot += tr.layers[HISTORY[0]].att[HISTORY[1]][i][i - 2]; hs.nRest++; } }
      if (i >= 2 && role === 2) { hs.ownVal += tr.layers[OWNER[0]].att[OWNER[1]][i][i - 2]; hs.nOwnVal++; }
      if (role === 0 && i >= 5) {
        let same = 0, verbs = 0, any = false;
        for (let j = 1; j < i; j++) { const s0 = j - ((j - 1) % 4); if (w[s0] === w[i] && s0 !== i) { any = true; same += tr.layers[HISTORY[0]].att[HISTORY[1]][i][j]; if ((j - 1) % 4 === 1) verbs += tr.layers[HISTORY[0]].att[HISTORY[1]][i][j]; } }
        if (any) { hs.hist += same; hs.histVerb += verbs; hs.nHist++; }
      }
    }
  }
  claim('the model\'s probabilities are close to the true rules (mean distance below 2%)', tv / n < 0.02, 'mean total-variation distance ' + pc(tv / n) + ' over ' + n + ' predictions');
  claim('lookups: the model\'s top choice is the stated answer', right / lookups > 0.995, right + ' of ' + lookups);
  console.log('\nSection 5: what each head does (averages over the same stories)');
  claim('head 1.1: a verb looks at the name that began its sentence', hs.ownVerb / hs.nOwnVerb > 0.85, pc(hs.ownVerb / hs.nOwnVerb));
  claim('head 1.1: a drink or animal looks at the name that began its sentence', hs.ownVal / hs.nOwnVal > 0.55, pc(hs.ownVal / hs.nOwnVal));
  claim('head 2.2: from "orders"/"feeds", most weight goes to the stated answer', hs.look / hs.nLook > 0.65, pc(hs.look / hs.nLook));
  claim('head 2.2: with nothing to find it rests on its own token', hs.lookSelf / hs.nSelf > 0.7, pc(hs.lookSelf / hs.nSelf));
  claim('head 2.1: from a name, it looks at earlier sentences about the same person', hs.hist / hs.nHist > 0.9, pc(hs.hist / hs.nHist));
  claim('head 2.1: ... and mostly at their verbs', hs.histVerb / hs.nHist > 0.6, pc(hs.histVerb / hs.nHist));
  claim('head 1.2: from a verb it looks at earlier things of the kind the verb calls for, not the other kind', hs.helpKind / hs.nHelp > 0.3 && hs.helpOther / hs.nHelp < 0.06, pc(hs.helpKind / hs.nHelp) + ' vs ' + pc(hs.helpOther / hs.nHelp));
  console.log('     (head 2.1 from a verb, weight on the full stop before the sentence: ' + pc(hs.restDot / hs.nRest) + ')');
}

console.log('\nSection 4: the walk through Figure 6');
{
  const r = run(MAIN), T = r.T;
  const l1 = Math.max(r.att(0, 0, 10, 9), r.att(0, 1, 10, 9));
  claim('layer 1: "orders" reads the name of its sentence, "Kari"', l1 > 0.9, pc(l1));
  const [t1, p1] = r.lensTop(2);
  claim('stopping after layer 1, the best guess is "tea", Kari\'s habit', t1 === 'tea', t1 + ' ' + pc(p1));
  const l2 = Math.max(r.att(1, 0, 10, 3), r.att(1, 1, 10, 3));
  claim('layer 2: "orders" reads "milk"', l2 > 0.7 && r.att(LOOKUP[0], LOOKUP[1], 10, 3) === l2, pc(l2));
  const [t2, p2] = r.lensTop(3);
  claim('after attention in layer 2 the guess has changed to "milk"', t2 === 'milk', t2 + ' ' + pc(p2));
  claim('the other dark line in layer 2 goes to a full stop, from head 2.1', r.att(HISTORY[0], HISTORY[1], 10, 8) > 0.7, pc(r.att(HISTORY[0], HISTORY[1], 10, 8)));
  claim('... and that head adds nothing here: without it the answer is unchanged', run(MAIN, off(key(HISTORY))).P('milk') > 0.99, pc(run(MAIN, off(key(HISTORY))).P('milk')));
  claim('"milk" itself read "Kari" in layer 1, two tokens back', r.att(OWNER[0], OWNER[1], 3, 1) > 0.6, pc(r.att(OWNER[0], OWNER[1], 3, 1)));
}

console.log('\nSection 5: the test bench');
{
  claim('1 everything on: milk', run(MAIN).top === 'milk');
  let r = run('<s> Kari likes cocoa . Ola likes juice . Kari orders'); claim('2 change the fact: the answer follows (cocoa)', r.top === 'cocoa' && r.P('cocoa') > 0.99, pc(r.P('cocoa')));
  r = run('<s> Kari likes milk . Ola likes juice . Ola orders'); claim('3 ask about Ola: juice', r.top === 'juice' && r.P('juice') > 0.99, pc(r.P('juice')));
  r = run('<s> Kari likes milk . Kari keeps goats . Ola likes juice . Kari feeds'); claim('4 ask for the animals: goats', r.top === 'goats' && r.P('goats') > 0.99, pc(r.P('goats')));
  r = run('<s> Ola likes juice . Kari orders'); claim('5 no fact: tea close to 80%, and not Ola\'s juice', r.top === 'tea' && between(r.P('tea'), 0.7, 0.86) && r.P('juice') < 0.08, 'tea ' + pc(r.P('tea')) + ', juice ' + pc(r.P('juice')));
  r = run(MAIN, off(key(LOOKUP))); claim('6 lookup head off: the model answers with Kari\'s habit, tea', r.top === 'tea' && r.P('tea') > 0.8 && r.P('milk') < 0.05, 'tea ' + pc(r.P('tea')) + ', milk ' + pc(r.P('milk')));
  r = run(MAIN, { ablateAt: { [key(OWNER)]: new Set([3]) } });
  claim('7 head 1.1 off at "milk" only: the lookup goes to the other drink, juice', r.top === 'juice' && r.P('juice') > 0.95, pc(r.P('juice')));
  claim('7 ... because the lookup head no longer finds "milk"', r.att(LOOKUP[0], LOOKUP[1], 10, 3) < 0.1 && run(MAIN).att(LOOKUP[0], LOOKUP[1], 10, 3) > 0.7, pc(run(MAIN).att(LOOKUP[0], LOOKUP[1], 10, 3)) + ' -> ' + pc(r.att(LOOKUP[0], LOOKUP[1], 10, 3)));
  r = run('<s> Kari likes milk . Ola likes juice . Ola orders', off(key(OWNER))); claim('8 "whose sentence?" off, asking about Ola: a drink from the story, but the wrong one', r.top === 'milk', 'milk ' + pc(r.P('milk')) + ', juice ' + pc(r.P('juice')));
  const a = run('<s> Kari likes milk . Ola likes juice . Kari'), b = run('<s> Kari likes milk . Ola likes juice . Kari', off(key(HISTORY)));
  claim('9 with all heads on, "likes" is out after Kari\'s drink was stated', a.P('likes') < 0.02 && between(a.P('orders'), 0.42, 0.58), 'likes ' + pc(a.P('likes')) + ', orders ' + pc(a.P('orders')));
  claim('9 "what has been said?" off: "likes" is back among the guesses', b.P('likes') > 0.15, 'likes ' + pc(b.P('likes')));
  // the same knock-outs over all two-fact prompts in which the three possible answers differ
  const tally = (o, mk) => { let n = 0, right = 0, other = 0, habit = 0;
    for (const p1 of G.names) for (const p2 of G.names) if (p1 !== p2) for (const d1 of G.drinks) for (const d2 of G.drinks) for (const ask of [0, 1]) {
      if (d1 === d2) continue; const x = ask ? p2 : p1, want = ask ? d2 : d1, wrong = ask ? d1 : d2, hab = FAV.drink[x];
      if (d1 === hab || d2 === hab) continue;
      const t = run(`<s> ${p1} likes ${d1} . ${p2} likes ${d2} . ${x} orders`, mk ? mk(ask ? 7 : 3) : o).top; n++;
      if (t === want) right++; else if (t === wrong) other++; else if (t === hab) habit++; }
    return { n, right: right / n, other: other / n, habit: habit / n }; };
  let t = tally({}); claim('over 1,200 two-fact prompts: all correct with everything on', t.right === 1, pc(t.right));
  t = tally(off(key(LOOKUP))); claim('... lookup head off: never correct, almost always the habit', t.right < 0.02 && t.habit > 0.95, 'right ' + pc(t.right) + ', habit ' + pc(t.habit));
  t = tally(off(key(OWNER))); claim('... "whose sentence?" off: a coin flip between the two drinks in the story', between(t.right, 0.4, 0.6) && between(t.other, 0.4, 0.6), 'right ' + pc(t.right) + ', other ' + pc(t.other));
  t = tally(null, (pos) => ({ ablateAt: { [key(OWNER)]: new Set([pos]) } })); claim('... head 1.1 off at the right drink only: the lookup mostly fails', t.right < 0.45, 'right ' + pc(t.right));
  t = tally(null, () => ({ ablateAt: { [key(OWNER)]: new Set([10]) } })); claim('... head 1.1 off at the asking token only: a coin flip (the query no longer knows who asks)', between(t.right, 0.4, 0.6), 'right ' + pc(t.right));
  t = tally(off(key(HELPER))); claim('... head 1.2 off: still about nine lookups in ten right', between(t.right, 0.85, 0.95), 'right ' + pc(t.right));
  t = tally(off(key(HISTORY))); claim('... head 2.1 off: lookups unaffected', t.right > 0.99, 'right ' + pc(t.right));
}

console.log('\nFigure 8 and section 7');
{
  const r = run(MAIN);
  claim('lookup head from "orders": most weight on "milk"', r.att(LOOKUP[0], LOOKUP[1], 10, 3) > 0.7, pc(r.att(LOOKUP[0], LOOKUP[1], 10, 3)));
  const [b, pb] = r.lensTop(3), [a, pa] = r.lensTop(4);
  claim('just before the MLP of layer 2, "milk" leads but is not yet a clear answer', b === 'milk' && pb < 0.7, pc(pb));
  claim('just after it, "milk" is decisive', a === 'milk' && pa > 0.99, pc(pa));
}

console.log('\nExample prompts in the menu');
{
  const P = (t) => run(t);
  claim('"Text beats habit": cocoa', P('<s> Kari likes cocoa . Kari orders').P('cocoa') > 0.99);
  const long = P('<s> Nora keeps bees . Lars likes cocoa . Nora likes water . Lars keeps pigs . Emil likes tea . Nora orders');
  claim('"A longer story": water', long.top === 'water' && long.P('water') > 0.97, pc(long.P('water')));
  const v = P('<s> Kari likes milk . Ola keeps hens . Kari');
  claim('"Which verb?": orders about 50%, keeps about 40%, feeds about 10%, likes out', between(v.P('orders'), 0.42, 0.58) && between(v.P('keeps'), 0.32, 0.48) && between(v.P('feeds'), 0.05, 0.16) && v.P('likes') < 0.02,
    ['orders', 'keeps', 'feeds', 'likes'].map((w) => w + ' ' + pc(v.P(w))).join(', '));
  const w = P('<s> Kari likes milk . Ola keeps hens .');
  claim('"Who is next?": people in the story twice as likely, and the story may end', between(w.P('Kari'), 0.15, 0.25) && between(w.P('Ola'), 0.15, 0.25) && between(w.P('<end>'), 0.15, 0.25) && between(w.P('Nora'), 0.07, 0.13),
    ['Kari', 'Ola', 'Nora', '<end>'].map((x) => x + ' ' + pc(w.P(x))).join(', '));
  for (const t of ['<s> Kari likes milk . Ola likes juice . Kari orders', '<s> Kari likes milk . Ola likes juice . Ola orders', '<s> Kari likes milk . Kari keeps goats . Ola likes juice . Kari feeds',
    '<s> Ola likes juice . Kari orders', '<s> Kari likes cocoa . Kari orders', '<s> Nora keeps bees . Lars likes cocoa . Nora likes water . Lars keeps pigs . Emil likes tea . Nora orders',
    '<s> Kari likes milk . Ola keeps hens . Kari', '<s> Kari likes milk . Ola keeps hens .', '<s>']) {
    const a = World.analyse(t.split(' ')); if (!a.ok) claim('example is a valid story: ' + t, false, a.error);
  }
  claim('all example prompts are valid stories', true);
}

console.log('\nSection 10: training (the model saved along the way)');
{
  const at = (step) => pack.checkpoints.findIndex((c) => c.step === step);
  const cks = pack.checkpoints;
  claim('step 100: grammar is there (loss below 1.6) but lookups are at chance', cks[at(100)].ce < 1.6 && between(cks[at(100)].recall_acc, 0.1, 0.25), 'loss ' + cks[at(100)].ce + ', lookups ' + pc(cks[at(100)].recall_acc));
  let r = run(MAIN, {}, at(100)); const ds = G.drinks.map((d) => r.P(d));
  claim('step 100, first example: all six drinks about equally likely', ds.every((x) => between(x, 0.1, 0.22)), ds.map(pc).join(' '));
  claim('steps 200 to 1,000: about two lookups in three are right (a plateau)', [200, 300, 400, 600, 800, 1000].every((s) => between(cks[at(s)].recall_acc, 0.62, 0.74)), [200, 300, 400, 600, 800, 1000].map((s) => pc(cks[at(s)].recall_acc)).join(' '));
  r = run(MAIN, {}, at(400)); claim('step 400, first example: undecided between the two drinks in the story', between(r.P('milk'), 0.3, 0.5) && between(r.P('juice'), 0.3, 0.5), 'milk ' + pc(r.P('milk')) + ', juice ' + pc(r.P('juice')));
  r = run('<s> Kari likes milk . Kari orders', {}, at(400)); claim('step 400, one drink in the story: that drink, 8 times in 10', between(r.P('milk'), 0.75, 0.9), pc(r.P('milk')));
  r = run(MAIN, {}, at(1500)); claim('step 1,500, first example: still undecided', between(r.P('milk'), 0.35, 0.55) && between(r.P('juice'), 0.35, 0.55), 'milk ' + pc(r.P('milk')) + ', juice ' + pc(r.P('juice')));
  r = run(MAIN, {}, at(3000)); claim('step 3,000, first example: milk, nearly certain', r.P('milk') > 0.97, pc(r.P('milk')));
  claim('lookups right: 76% at step 1,500, 93% at 3,000, all of them from step 6,000', between(cks[at(1500)].recall_acc, 0.72, 0.8) && between(cks[at(3000)].recall_acc, 0.9, 0.96) && cks[at(6000)].recall_acc > 0.999 && cks[LAST].recall_acc > 0.999,
    [1500, 3000, 6000, 8000].map((s) => pc(cks[at(s)].recall_acc)).join(' '));
  claim('final loss within 0.01 of the best possible', cks[LAST].ce - cks[LAST].floor < 0.01, cks[LAST].ce + ' vs ' + cks[LAST].floor);
  claim('habit is learned early: above 60% of the 80% by step 400', cks[at(400)].prior_pfav > 0.6, pc(cks[at(400)].prior_pfav));
  claim('the loss moves by only a few hundredths between step 1,500 and step 6,000', between(cks[at(1500)].ce - cks[at(6000)].ce, 0.02, 0.06), (cks[at(1500)].ce - cks[at(6000)].ce).toFixed(3));
}

console.log('\nSection 12: with and without the text');
{
  const a = run('<s> Emil orders'), b = run('<s> Emil likes water . Emil orders');
  claim('"Emil orders" alone: his usual drink, cocoa, about 80%', a.top === 'cocoa' && between(a.P('cocoa'), 0.72, 0.88), pc(a.P('cocoa')));
  claim('with "Emil likes water ." in front: water', b.top === 'water' && b.P('water') > 0.99, pc(b.P('water')));
}

console.log('\nSection 3: the map of token vectors');
{
  const m = model(), D = m.D;
  const rows = V.map((_, i) => Array.from(m.W.tok.data.subarray(i * D, i * D + D)));
  const mean = rows[0].map((_, j) => rows.reduce((a, r) => a + r[j], 0) / rows.length);
  const X = rows.map((r) => r.map((v, j) => v - mean[j]));
  let v = X[0].map((_, i) => Math.sin(i * 1.7) + 0.3);
  for (let it = 0; it < 300; it++) { const w = new Array(D).fill(0); for (const r of X) { const d = r.reduce((a, x, j) => a + x * v[j], 0); for (let j = 0; j < D; j++) w[j] += d * r[j]; } const n = Math.hypot(...w); v = w.map((x) => x / n); }
  const pc1 = (w) => X[stoi[w]].reduce((a, x, j) => a + x * v[j], 0);
  const sgn = Math.sign(pc1('milk'));
  claim('the six drinks sit together on one side of the map', G.drinks.every((d) => Math.sign(pc1(d)) === sgn));
  claim('the six animals sit together on the other side', G.animals.every((d) => Math.sign(pc1(d)) === -sgn));
  claim('"likes" and "orders" are on the animals\' side, "keeps" and "feeds" on the drinks\' side', Math.sign(pc1('likes')) === -sgn && Math.sign(pc1('orders')) === -sgn && Math.sign(pc1('keeps')) === sgn && Math.sign(pc1('feeds')) === sgn);
  const spread = (ws) => Math.max(...ws.map((w) => Math.abs(pc1(w))));
  claim('the names stay near the middle', spread(G.names) < 0.35 * Math.min(...G.drinks.concat(G.animals).map((w) => Math.abs(pc1(w)))), 'names within ' + spread(G.names).toFixed(2));
  const norm = (w) => Math.hypot(...rows[stoi[w]]);
  claim('the row for <end> is almost empty (it is never an input)', norm('<end>') < 0.3 * norm('milk'), norm('<end>').toFixed(2) + ' vs ' + norm('milk').toFixed(2));
}

console.log(`\n${passed} claims hold, ${failed} fail`);
process.exit(failed ? 1 : 0);
