// The worksheet's arithmetic and every practice task, checked against calculations written a second time here.
//   node tests/paper.js
const P = require('../src/js/paper.js');
const Q = require('../src/js/quiz.js');
let failed = 0, passed = 0;
function ok(text, cond, detail) { if (cond) passed++; else { failed++; console.log('  FAIL ' + text + (detail ? '   [' + detail + ']' : '')); } }
const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;
const same = (A, B, tol = 1e-9) => A.length === B.length && A.every((r, i) => r.length === B[i].length && r.every((x, j) => (x === B[i][j]) || near(x, B[i][j], tol)));
const r2 = (x) => Math.round(x * 100) / 100;

// ---- a second implementation of one head, written with plain loops, one reader at a time
function slowHead(X, WQ, WK, WV) {
  const n = X.length, proj = (x, W) => [x[0] * W[0][0] + x[1] * W[1][0], x[0] * W[0][1] + x[1] * W[1][1]];
  const A = [], Z = [];
  for (let i = 0; i < n; i++) {
    const q = proj(X[i], WQ), e = [];
    for (let j = 0; j < n; j++) { const k = proj(X[j], WK); e.push(j > i ? 0 : Math.exp((q[0] * k[0] + q[1] * k[1]) / Math.sqrt(2))); }
    const tot = e.reduce((a, b) => a + b, 0), w = e.map((x) => x / tot), z = [0, 0];
    for (let j = 0; j < n; j++) { const v = proj(X[j], WV); z[0] += w[j] * v[0]; z[1] += w[j] * v[1]; }
    A.push(w); Z.push(z);
  }
  return { A, Z };
}

// ---- the example the worksheet opens with, worked by hand
{
  const d = P.DEFAULT, h = P.head(d.X, d.WQ, d.WK, d.WV);
  ok('Q of the first example', same(h.Q, [[-1, 1], [1, 0], [1, 1]]));
  ok('K of the first example', same(h.K, [[1, 2], [0, -1], [1, 0]]));
  ok('V of the first example', same(h.V, [[2, 1], [-1, 1], [0, 3]]));
  ok('Q·K^T of the first example', same(h.S, [[1, -1, -1], [1, 0, 1], [3, -1, 1]]));
  ok('mask: 0 on and below the diagonal, −∞ above', h.M.every((r, i) => r.every((x, j) => x === (j > i ? -Infinity : 0))));
  ok('row of likes: 0.67, 0.33, 0', same([h.A[1].map(r2)], [[0.67, 0.33, 0]]), h.A[1].join(' '));
  ok('row of milk: 0.77, 0.05, 0.19', same([h.A[2].map(r2)], [[0.77, 0.05, 0.19]]), h.A[2].join(' '));
  ok('output for milk: 1.49, 1.37', same([h.Z[2].map(r2)], [[1.49, 1.37]]), h.Z[2].join(' '));
  ok('output for likes: 1.01, 1', same([h.Z[1].map(r2)], [[1.01, 1]]), h.Z[1].join(' '));
  ok('output for Kari is its own value', same([h.Z[0]], [[2, 1]]));
  const tri = (V) => Math.abs((V[1][0] - V[0][0]) * (V[2][1] - V[0][1]) - (V[2][0] - V[0][0]) * (V[1][1] - V[0][1])) / 2;
  ok('the three values make a real triangle', tri(h.V) === 3);
}
// ---- weights times values, the textbook case: 0.15·(2,0) + 0.63·(0,2) + 0.22·(1,1) = (0.52, 1.48)
{
  const z = P.mul([[0.15, 0.63, 0.22]], [[2, 0], [0, 2], [1, 1]])[0];
  ok('weights times values gives (0.52, 1.48)', near(z[0], 0.52) && near(z[1], 1.48), z.join(' '));
  ok('softmax ignores −∞ and sums to 1', near(P.softmax([1, -Infinity, 1]).reduce((a, b) => a + b, 0), 1) && P.softmax([1, -Infinity, 1])[1] === 0);
}
// ---- random sheets: same result as the slow version, and the properties the text states
{
  const r = P.rng(20261203);
  let bad = 0, rows = 0, tri = 0, peaked = 0, range = 0;
  for (let t = 0; t < 400; t++) {
    const s = P.randomSheet(r), h = P.head(s.X, s.WQ, s.WK, s.WV), g = slowHead(s.X, s.WQ, s.WK, s.WV);
    if (!same(h.A, g.A, 1e-12) || !same(h.Z, g.Z, 1e-12)) bad++;
    if (!h.A.every((row, i) => near(row.reduce((a, b) => a + b, 0), 1, 1e-12) && row.every((x, j) => (j > i ? x === 0 : x > 0)))) rows++;
    if (h.A[0][0] !== 1) rows++;
    if (Math.max(...h.A[2]) > 0.9) peaked++;
    if ([s.X, s.WQ, s.WK, s.WV].flat(2).some((x) => !Number.isInteger(x) || x < -1 || x > 2)) range++;
    // the output lies inside the triangle of the values: it is a mix with positive weights that add up to 1
    const [a, b, c] = h.V, z = h.Z[2], det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(det) > 1e-9) { const u = ((z[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (z[1] - a[1])) / det, v = ((b[0] - a[0]) * (z[1] - a[1]) - (z[0] - a[0]) * (b[1] - a[1])) / det; if (!(u > 0 && v > 0 && u + v < 1)) tri++; }
  }
  ok('400 random sheets agree with the slow implementation', bad === 0, bad + ' differ');
  ok('rows add up to 1, nothing above the diagonal, first token reads itself', rows === 0);
  ok('the output for the last token is inside the triangle of the values', tri === 0, tri + ' outside');
  ok('new numbers never put more than 90% on one token', peaked === 0);
  ok('new numbers are whole numbers between −1 and 2', range === 0);
}

// ---- every practice task, 300 times each
const REF = {
  wsum: (d) => [0, 1].map((k) => d.w.reduce((s, x, j) => s + x * d.V[j][k], 0)),
  score: (d) => [d.q.reduce((s, x, i) => s + x * d.k[i], 0) / 2],
  softmax: (d) => { const e = d.s.map((x) => Math.exp(x)); return [e[d.j] / e.reduce((a, b) => a + b, 0)]; },
  mask: (d) => { const e = d.s.slice(0, d.i + 1).map((x) => Math.exp(x)); return [e[d.j] / e.reduce((a, b) => a + b, 0), 0]; },
  project: (d) => [d.x[0] * d.W[0][0] + d.x[1] * d.W[1][0], d.x[0] * d.W[0][1] + d.x[1] * d.W[1][1]],
  chain: (d) => { const s = d.K.map((k) => (d.q[0] * k[0] + d.q[1] * k[1]) / Math.sqrt(2)), e = s.map((x) => Math.exp(x)), t = e[0] + e[1]; return [0, 1].map((c) => (e[0] * d.V[0][c] + e[1] * d.V[1][c]) / t); },
  temp: (d) => { const e = d.l.map((x) => Math.exp(x / d.t)); return [Math.max(...e) / e.reduce((a, b) => a + b, 0)]; },
  topk: (d) => [d.d[0] / d.d.slice(0, d.k).reduce((a, b) => a + b, 0)],
  topp: (d) => { let acc = 0, c = 0; for (const x of d.d) { if (acc >= d.p) break; acc += x; c++; } return [c]; },
  count: (d) => (d.v === 0 ? [d.N * (d.N + 1) / 2] : d.v === 1 ? [d.N, d.N] : [d.N * d.dk]),
  loss: (d) => [-Math.log(d.p)],
  cosine: (d) => [(d.a[0] * d.c[0] + d.a[1] * d.c[1]) / (Math.hypot(...d.a) * Math.hypot(...d.c))],
  resid: (d) => [d.x[0] + d.a[0] + d.m[0], d.x[1] + d.a[1] + d.m[1]],
  // older methods and BERT
  ng_prob: (d) => [d.c / d.C],
  ng_sent: (d) => { let p = 1; for (const x of d.ps) p *= x; return [p]; },
  ng_pp: (d) => [Math.exp(-Math.log(d.p) / d.N)],
  ng_laplace: (d) => [(d.c + 1) / (d.C + d.V)],
  tf_idf: (d) => [(d.raw ? d.count : 1 + Math.log(d.count) / Math.LN10) * (Math.log(d.N / d.df) / Math.LN10)],
  tf_cos: (d) => { let dp = 0, a = 0, c = 0; for (let i = 0; i < 3; i++) { dp += d.a[i] * d.c[i]; a += d.a[i] ** 2; c += d.c[i] ** 2; } return [dp / Math.sqrt(a * c)]; },
  sg_pairs: (d) => { let k = 0; for (let t = 0; t < d.m; t++) for (let c = 0; c < d.m; c++) if (c !== t && Math.abs(c - t) <= d.L) k++; return [k]; },
  sg_sigmoid: (d) => [1 / (1 + Math.exp(-(d.w[0] * d.c[0] + d.w[1] * d.c[1])))],
  sg_loss: (d) => [Math.log(1 + Math.exp(-d.a)) + Math.log(1 + Math.exp(d.b))],
  w2v_analogy: (d) => [d.king[0] - d.man[0] + d.woman[0], d.king[1] - d.man[1] + d.woman[1]],
  bert_count: (d) => [d.n0 * 15 / 100, d.n0 * 12 / 100, d.n0 * 15 / 1000],
  bert_loss: (d) => [-(Math.log(d.ps[0]) + Math.log(d.ps[1]) + Math.log(d.ps[2])) / 3],
};
const texts = (t) => JSON.stringify([t.q, t.why, t.options || '', t.items || '', t.pairs || '', t.fields || '']);
const balanced = (s) => ['b', 'i', 'sub', 'sup', 'code'].every((tag) => (s.match(new RegExp('<' + tag + '>', 'g')) || []).length === (s.match(new RegExp('</' + tag + '>', 'g')) || []).length);
const asTyped = (x, comma, dec = 2) => { const s = x.toFixed(dec); return comma ? s.replace('.', ',') : s; };
const ids = Object.keys(Q.T);
ok('every task belongs to exactly one group', ids.every((id) => Object.values(Q.BANK).filter((g) => g.includes(id)).length === 1) && Object.values(Q.BANK).flat().length === ids.length);
ok('every calculation has a reference answer', Q.BANK.num.concat(Q.BANK.more_num).every((id) => REF[id]));
for (const id of ids) {
  let bad = [];
  for (let seed = 1; seed <= 300; seed++) {
    const t = Q.make(id, seed * 7919);
    const say = (m) => { if (bad.length < 3) bad.push(seed + ': ' + m); };
    const tx = texts(t);
    if (/undefined|NaN|Infinity|\[object/.test(tx)) say('broken text');
    if (!balanced(tx)) say('unbalanced tags');
    if (!t.topic || !t.sec || !t.q.length) say('missing topic, section or question');
    if (t.kind === 'num') {
      const ref = REF[id](t.data);
      if (ref.length !== t.fields.length || ref.some((x, i) => !near(x, t.fields[i].ans, 1e-9))) say('answer ' + t.fields.map((f) => f.ans) + ' but reference ' + ref);
      if (t.fields.some((f) => !Number.isFinite(f.ans))) say('answer is not a number');
      if (Q.grade(t, t.fields.map((f) => asTyped(f.ans, false, f.dec))).score !== 1) say('rounded answer not accepted');
      if (Q.grade(t, t.fields.map((f) => asTyped(f.ans, true, f.dec))).score !== 1) say('answer with a decimal comma not accepted');
      if (t.fields.some((f) => Q.shown(f) === '' || /NaN/.test(Q.shown(f)))) say('answer cannot be written out');
      if (Q.grade(t, t.fields.map((f) => String(f.ans + 0.5))).score !== 0) say('wrong answer accepted');
      if (Q.grade(t, t.fields.map(() => '')).score !== 0) say('empty answer accepted');
    } else if (t.kind === 'single') {
      const right = t.options.filter((o) => o.ok).length;
      if (right !== 1) say(right + ' right options');
      if (new Set(t.options.map((o) => o.t)).size !== t.options.length) say('duplicate options');
      t.options.forEach((o, i) => { if (Q.grade(t, i).score !== (o.ok ? 1 : 0)) say('marking'); });
      if (Q.grade(t, null).score !== 0) say('no answer scored');
    } else if (t.kind === 'multi') {
      const right = t.options.map((o, i) => (o.ok ? i : -1)).filter((i) => i >= 0), wrong = t.options.map((o, i) => (o.ok ? -1 : i)).filter((i) => i >= 0);
      if (t.options.length !== 5 || right.length < 2 || right.length > 3) say('shape');
      if (wrong.some((i) => !t.options[i].why)) say('a wrong statement without an explanation');
      if (Q.grade(t, right).score !== 1) say('all right ticks should give 1');
      if (Q.grade(t, []).score !== 0) say('no ticks should give 0');
      if (Q.grade(t, [right[0], wrong[0]]).score !== 0) say('one right and one wrong should cancel');
      if (!near(Q.grade(t, right.concat([wrong[0]])).score, (right.length - 1) / right.length)) say('a wrong tick should cost one point');
      if (Q.grade(t, wrong).score !== 0) say('never below zero');
    } else if (t.kind === 'order') {
      const idn = t.items.map((_, i) => i);
      if (t.items.length < 4 || t.shown.slice().sort().join() !== idn.join() || t.shown.join() === idn.join()) say('shape');
      if (Q.grade(t, idn).score !== 1 || Q.grade(t, idn.slice().reverse()).score > 0.34) say('marking');
    } else if (t.kind === 'match') {
      const idn = t.pairs.map((_, i) => i);
      if (t.pairs.length !== 4 || new Set(t.pairs.map((p) => p[0])).size !== 4 || new Set(t.pairs.map((p) => p[1])).size !== 4 || t.right.slice().sort().join() !== idn.join()) say('shape');
      if (Q.grade(t, idn).score !== 1 || Q.grade(t, [1, 0, 2, 3]).score !== 0.5) say('marking');
    } else say('unknown kind');
    // tasks that read a figure: the right answer has to be what the figure shows
    if (id === 'f_read') {
      const row = t.data.A[t.data.i], top = row.indexOf(Math.max(...row));
      if (!t.options[top].ok || row.filter((x) => x > row[top] - 0.08).length !== 1) say('largest weight is not the right option');
    }
    if (id === 'f_read' || id === 'f_fault') {
      const faulty = [];
      t.data.A.forEach((row, i) => { if (row.some((x) => x < 0) || !near(row.reduce((a, b) => a + b, 0), 1, 1e-9) || row.some((x, j) => j > i && x !== 0)) faulty.push(i); });
      const want = id === 'f_fault' && t.data.bad >= 0 ? [t.data.bad] : [];
      if (faulty.join() !== want.join()) say('faulty rows ' + faulty + ', task says ' + want);
      if (id === 'f_fault' && t.options.findIndex((o) => o.ok) !== (t.data.bad < 0 ? 3 : t.data.bad)) say('right option does not match the faulty row');
    }
    if (id === 'c_pattern') {
      const above = t.data.mats.map((A) => A.some((row, i) => row.some((x, j) => j > i && x > 0)));
      const sums = t.data.mats.every((A) => A.every((row) => near(row.reduce((a, b) => a + b, 0), 1, 1e-9) && row.every((x) => x >= 0)));
      if (!sums || above.filter(Boolean).length !== 1 || t.options.findIndex((o) => o.ok) !== above.indexOf(true)) say('exactly one matrix may read ahead, and it must be the right option');
    }
    if (id === 'topk' || id === 'topp') { if (t.q[1].bars.reduce((s, x) => s + x[1], 0).toFixed(6) !== '1.000000') say('bars do not add up to 1'); }
    if (id === 'wsum' && !near(t.data.w.reduce((a, b) => a + b, 0), 1, 1e-12)) say('weights do not add up to 1');
  }
  ok('task ' + id + ' (300 versions)', bad.length === 0, bad.join(' | '));
}
// ---- sets
for (const mode of Object.keys(Q.MODES)) {
  let bad = 0;
  for (let s = 1; s <= 200; s++) {
    const p = Q.plan(mode, P.rng(s)), want = Q.MODES[mode].take.reduce((a, x) => a + x[1], 0);
    if (p.length !== want || new Set(p).size !== p.length) bad++;
    for (const [kind, k] of Q.MODES[mode].take) if (p.filter((id) => Q.BANK[kind].includes(id)).length !== k) bad++;
    if ((mode === 'mixed' || mode === 'calc') && !['wsum', 'softmax', 'mask'].every((id) => p.includes(id))) bad++;
    if (mode === 'more' && p.some((id) => !Q.BANK.more_num.includes(id) && !Q.BANK.more_con.includes(id))) bad++;
    if (mode !== 'more' && p.some((id) => Q.BANK.more_num.includes(id) || Q.BANK.more_con.includes(id))) bad++;
  }
  ok('sets of kind "' + mode + '" have the right make-up', bad === 0);
}
ok('numbers typed with comma, minus sign or spaces are read', Q.parseNum('0,52') === 0.52 && Q.parseNum(' −1.5 ') === -1.5 && Q.parseNum('-0,7') === -0.7 && Number.isNaN(Q.parseNum('')) && Number.isNaN(Q.parseNum('abc')));
console.log('\n' + passed + ' checks hold, ' + failed + ' fail');
process.exit(failed ? 1 : 0);
