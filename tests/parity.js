// Check that the JavaScript model reproduces the PyTorch model.
const fs = require('fs');
const path = require('path');
const TModel = require('../src/js/model.js');
const pack = JSON.parse(fs.readFileSync(path.join(__dirname, '../src/weights.json'), 'utf8'));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'parity.json'), 'utf8'));
const m = TModel.load(pack);
const stoi = {}; pack.vocab.forEach((w, i) => { stoi[w] = i; });
let worst = 0, worstAtt = 0, worstAbl = 0, worstSum = 0, worstStep = 0;
for (const c of ref.cases) {
  const ids = c.words.map((w) => stoi[w]);
  const tr = TModel.forward(m, ids);
  for (let t = 0; t < ids.length; t++) for (let v = 0; v < m.V; v++) worst = Math.max(worst, Math.abs(tr.logits[t][v] - c.logits[t][v]));
  for (let l = 0; l < m.L; l++) for (let h = 0; h < m.H; h++) for (let i = 0; i < ids.length; i++) for (let j = 0; j < ids.length; j++)
    worstAtt = Math.max(worstAtt, Math.abs(tr.layers[l].att[h][i][j] - c.att[l][h][i][j]));
  // the one-token-at-a-time version must give the same numbers as the full pass, with and without knock-outs
  for (const o of [{}, { ablateHeads: new Set(['0.1', '1.0']), ablateMlps: new Set([1]) }]) {
    const full = TModel.forward(m, ids, o), st = TModel.stepper(m, o);
    ids.forEach((id, t) => { const out = st.push(id); for (let v = 0; v < m.V; v++) worstStep = Math.max(worstStep, Math.abs(out.logits[v] - full.logits[t][v])); });
  }
  const ab = TModel.forward(m, ids, { ablateHeads: new Set(['0.1', '1.0']), ablateMlps: new Set([1]) });
  for (let v = 0; v < m.V; v++) worstAbl = Math.max(worstAbl, Math.abs(ab.logits[ids.length - 1][v] - c.logits_ablated[v]));
  // direct effects of all parts must add up to the logits (up to the constant from the final bias)
  const t = ids.length - 1;
  const total = new Float64Array(m.V);
  const addv = (vec) => { const e = TModel.directEffect(m, tr, t, vec); for (let v = 0; v < m.V; v++) total[v] += e[v]; };
  addv(tr.x0[t]);
  for (let l = 0; l < m.L; l++) { for (let h = 0; h < m.H; h++) addv(tr.layers[l].headOut[h][t]); addv(tr.layers[l].mlpOut[t]); }
  const bias = TModel.matVec(m.W.unembed, Float64Array.from(m.W.lnf_b.data), m.V, m.D);
  for (let v = 0; v < m.V; v++) worstSum = Math.max(worstSum, Math.abs(total[v] + bias[v] - tr.logits[t][v]));
}
console.log(`cases ${ref.cases.length} | max |Δlogit| ${worst.toExponential(2)} | max |Δattention| ${worstAtt.toExponential(2)} | ablated ${worstAbl.toExponential(2)} | direct-effect sum ${worstSum.toExponential(2)} | stepper vs full pass ${worstStep.toExponential(2)}`);
if (worst > 2e-4 || worstAtt > 1e-5 || worstAbl > 2e-4 || worstSum > 1e-6 || worstStep > 1e-9) { console.log('PARITY FAILED'); process.exit(1); }
console.log('parity ok');
