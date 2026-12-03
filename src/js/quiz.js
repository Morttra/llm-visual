/* ---------------------------------------------------------------------------
   Exam practice: the tasks. Each generator returns a plain description of one
   task (text, numbers, the right answer and how to get there), so the tests
   can check every answer in Node. Drawing the tasks is done in figs-quiz.js.

   kinds: num    fill in one or more numbers
          single one right option
          multi  several right options; wrong ticks cost points
          order  put the steps in order
          match  pair each item with its description
   A block in `q` or `why` is either an HTML string or an object:
          {vecs: [[name, token, vector]]}, {mat, name, rows, cols, heat, given},
          {bars: [[label, p]]}, {block: true}
--------------------------------------------------------------------------- */
const Quiz = (() => {
  'use strict';
  const P = typeof Paper !== 'undefined' ? Paper : require('./paper.js');
  const { pick, int, shuffle, dot, softmax } = P;

  // numbers as text
  const f = (x, d = 2) => { const s = Math.abs(x).toFixed(d); return (x < 0 && Number(s) !== 0 ? '−' : '') + s; };
  /** Up to d decimals, without trailing zeros: 2, 1.5, −0.71 */
  const n = (x, d = 2) => { const t = Math.abs(x).toFixed(d).replace(/\.?0+$/, ''); return (x < 0 && Number(t) !== 0 ? '−' : '') + t; };
  const b = (x) => (x < 0 ? '(' + n(x) + ')' : n(x));                       // a negative factor goes in brackets
  const vt = (v) => '(' + v.map((x) => n(x)).join(', ') + ')';
  const sum = (a) => a.reduce((s, x) => s + x, 0);
  const prod = (a, c) => a.map((x, i) => b(x) + '·' + b(c[i])).join(' + ');
  const vec2 = (r, lo = -1, hi = 3) => [int(r, lo, hi), int(r, lo, hi)];
  const SENT = [['The', 'bank', 'failed'], ['Kari', 'likes', 'milk'], ['Ola', 'keeps', 'hens'], ['Nora', 'orders', 'tea'], ['Lars', 'feeds', 'pigs']];
  const SENT4 = [['The', 'bank', 'failed', 'today'], ['Kari', 'likes', 'cold', 'milk'], ['Ola', 'keeps', 'six', 'hens'], ['Emil', 'orders', 'more', 'water']];
  const tk = (w) => '«' + w + '»';
  const xl = (en, nb) => 'In Excel: <code>' + en + '</code>' + (nb ? ' (Norwegian: <code>' + nb + '</code>)' : '') + '.';

  const T = {};

  // ------------------------------------------------------------- numbers
  T.wsum = (r) => {
    const toks = pick(r, SENT);
    let a, c, e, V;
    do { a = int(r, 5, 80); c = int(r, 5, 80); e = 100 - a - c; } while (e < 5);
    do { V = toks.map(() => vec2(r)); } while (new Set(V.map(String)).size < 3);
    const w = [a, c, e].map((x) => x / 100);
    const z = [0, 1].map((k) => sum(w.map((x, j) => x * V[j][k])));
    return { kind: 'num', topic: 'Weighted sum of values', sec: 'paper', data: { w, V },
      q: ['For the text ' + tk(toks.join(' ')) + ', the last row of the attention matrix of one head is (' + w.map((x) => f(x)).join(', ') + '). The value vectors are:',
        { vecs: toks.map((t, j) => ['v<sub>' + (j + 1) + '</sub>', t, V[j]]) },
        'Work out the output vector <b>z</b> of this head for the last token, before it is joined with the other heads.'],
      fields: [{ label: 'z, 1st number', ans: z[0] }, { label: 'z, 2nd number', ans: z[1] }],
      why: ['Every value vector times its weight, added up: z = ' + w.map((x, j) => f(x) + '·' + vt(V[j])).join(' + ') + '.',
        '1st number: ' + w.map((x, j) => f(x) + '·' + b(V[j][0])).join(' + ') + ' = <b>' + n(z[0]) + '</b>',
        '2nd number: ' + w.map((x, j) => f(x) + '·' + b(V[j][1])).join(' + ') + ' = <b>' + n(z[1]) + '</b>'] };
  };

  T.score = (r) => {
    const toks = pick(r, SENT);
    let q, k;
    do { q = [0, 0, 0, 0].map(() => int(r, -1, 2)); k = [0, 0, 0, 0].map(() => int(r, -1, 2)); } while (!q.some(Boolean) || !k.some(Boolean) || dot(q, k) === 0);
    const d = dot(q, k);
    return { kind: 'num', topic: 'Score of a query and a key', sec: 'paper', data: { q, k },
      q: ['In one head, queries and keys are vectors of 4 numbers. The query of ' + tk(toks[2]) + ' is q = ' + vt(q) + ' and the key of ' + tk(toks[1]) + ' is k = ' + vt(k) + '.',
        'Which score for this pair goes into the softmax? Assume that ' + tk(toks[2]) + ' may read ' + tk(toks[1]) + '.'],
      fields: [{ label: 'score', ans: d / 2 }],
      why: ['Dot product: ' + prod(q, k) + ' = ' + n(d) + '.', 'Then divide by √d<sub>k</sub>. The vectors have 4 numbers, so √d<sub>k</sub> = √4 = 2: ' + n(d) + ' ∕ 2 = <b>' + n(d / 2) + '</b>.',
        xl('=SUMPRODUCT(q, k)/SQRT(4)', '=SUMMERPRODUKT(q; k)/ROT(4)')] };
  };

  T.softmax = (r) => {
    const toks = pick(r, SENT);
    let s;
    do { s = toks.map(() => int(r, -2, 6) / 2); } while (new Set(s).size < 2 || Math.max(...s) - Math.min(...s) > 3);
    const j = int(r, 0, 2), e = s.map(Math.exp), w = softmax(s);
    return { kind: 'num', topic: 'Softmax: scores to weights', sec: 'paper', data: { s, j },
      q: ['The last token of ' + tk(toks.join(' ')) + ' may read all three tokens. After scaling, its scores in one head are (' + s.map((x) => n(x)).join(', ') + ').',
        'Which attention weight does ' + tk(toks[j]) + ' get? Give two decimals.'],
      fields: [{ label: 'weight on ' + toks[j], ans: w[j] }],
      why: ['Take e to the power of each score: ' + s.map((x, i) => 'e<sup>' + n(x) + '</sup> = ' + f(e[i])).join(', ') + '. Their sum is ' + f(sum(e)) + '.',
        'The weight is this token’s share of the sum: ' + f(e[j]) + ' ∕ ' + f(sum(e)) + ' = <b>' + f(w[j]) + '</b>.',
        xl('=EXP(' + String(s[j]) + ')/(' + s.map((x) => 'EXP(' + String(x) + ')').join('+') + ')', 'EKSP')] };
  };

  T.mask = (r) => {
    const toks = pick(r, SENT4), i = int(r, 1, 2);
    let s;
    do { s = toks.map((_, j) => (j > i ? int(r, 4, 7) : int(r, -1, 4)) / 2); } while (new Set(s.slice(0, i + 1)).size < 2);
    const j = int(r, 0, i), av = s.slice(0, i + 1), e = av.map(Math.exp), w = softmax(av);
    return { kind: 'num', topic: 'Causal mask, then softmax', sec: 'paper', data: { s, i, j },
      q: ['A decoder reads ' + tk(toks.join(' ')) + '. In one head, the scaled scores in the row of ' + tk(toks[i]) + ' are, before the mask:',
        { mat: [s], rows: [toks[i]], cols: toks, name: 'scores' },
        'Which attention weight does ' + tk(toks[i]) + ' put on ' + tk(toks[j]) + ', and which on ' + tk(toks[3]) + '? Give two decimals.'],
      fields: [{ label: 'weight on ' + toks[j], ans: w[j] }, { label: 'weight on ' + toks[3], ans: 0 }],
      why: [tk(toks[i]) + ' is token ' + (i + 1) + ' of 4. The causal mask sets the score of every later token to −∞, so ' + toks.slice(i + 1).map(tk).join(' and ') + ' get the weight <b>0</b>, however high their scores were.',
        'Softmax over what is left: ' + av.map((x, a) => 'e<sup>' + n(x) + '</sup> = ' + f(e[a])).join(', ') + '; sum ' + f(sum(e)) + '. Weight on ' + tk(toks[j]) + ': ' + f(e[j]) + ' ∕ ' + f(sum(e)) + ' = <b>' + f(w[j]) + '</b>.'] };
  };

  T.project = (r) => {
    let x, W;
    do { x = vec2(r, -1, 3); W = [vec2(r, -1, 2), vec2(r, -1, 2)]; } while (!x[0] || !x[1] || W.flat().filter(Boolean).length < 3);
    const q = [x[0] * W[0][0] + x[1] * W[1][0], x[0] * W[0][1] + x[1] * W[1][1]];
    return { kind: 'num', topic: 'A query from a learned table', sec: 'paper', data: { x, W },
      q: ['A token’s vector is x = ' + vt(x) + '. The query table of a head is', { mat: W, name: 'W<sub>Q</sub>', given: true },
        'Work out the token’s query, q = x·W<sub>Q</sub>, with x as a row.'],
      fields: [{ label: 'q, 1st number', ans: q[0] }, { label: 'q, 2nd number', ans: q[1] }],
      why: ['Go along x and down a column of W<sub>Q</sub>.', '1st number, first column: ' + prod(x, [W[0][0], W[1][0]]) + ' = <b>' + n(q[0]) + '</b>',
        '2nd number, second column: ' + prod(x, [W[0][1], W[1][1]]) + ' = <b>' + n(q[1]) + '</b>'] };
  };

  T.chain = (r) => {
    const toks = pick(r, [['Kari', 'orders'], ['bank', 'failed'], ['Ola', 'feeds']]);
    let q, K, V, s;
    do { q = vec2(r, -1, 2); K = [vec2(r, -1, 2), vec2(r, -1, 2)]; V = [vec2(r), vec2(r)]; s = K.map((k) => dot(q, k)); }
    while (s[0] === s[1] || Math.abs(s[0] - s[1]) > 3 || String(V[0]) === String(V[1]) || !q.some(Boolean));
    const sc = s.map((x) => x / Math.SQRT2), w = softmax(sc), e = sc.map(Math.exp);
    const z = [0, 1].map((c) => w[0] * V[0][c] + w[1] * V[1][c]);
    return { kind: 'num', hard: true, topic: 'One whole lookup', sec: 'paper', data: { q, K, V },
      q: ['A text has two tokens, ' + tk(toks[0]) + ' and ' + tk(toks[1]) + '. In one head the vectors have two numbers each:',
        { vecs: [['q', toks[1], q], ['k<sub>1</sub>', toks[0], K[0]], ['k<sub>2</sub>', toks[1], K[1]], ['v<sub>1</sub>', toks[0], V[0]], ['v<sub>2</sub>', toks[1], V[1]]] },
        'Work out the output <b>z</b> of this head for ' + tk(toks[1]) + '. Give two decimals.'],
      fields: [{ label: 'z, 1st number', ans: z[0] }, { label: 'z, 2nd number', ans: z[1] }],
      why: ['Scores: q·k<sub>1</sub> = ' + prod(q, K[0]) + ' = ' + n(s[0]) + ' and q·k<sub>2</sub> = ' + prod(q, K[1]) + ' = ' + n(s[1]) + '.',
        'Divide by √d<sub>k</sub> = √2 ≈ 1.414: ' + f(sc[0]) + ' and ' + f(sc[1]) + '. ' + tk(toks[1]) + ' is the last token, so the mask removes nothing.',
        'Softmax: e<sup>' + f(sc[0]) + '</sup> = ' + f(e[0]) + ', e<sup>' + f(sc[1]) + '</sup> = ' + f(e[1]) + ', sum ' + f(sum(e)) + '. Weights: ' + f(w[0], 3) + ' and ' + f(w[1], 3) + '.',
        'Weighted sum: z = ' + f(w[0], 3) + '·' + vt(V[0]) + ' + ' + f(w[1], 3) + '·' + vt(V[1]) + ' = <b>(' + f(z[0]) + ', ' + f(z[1]) + ')</b>.'] };
  };

  T.temp = (r) => {
    const names = shuffle(r, ['tea', 'coffee', 'milk', 'juice', 'water']).slice(0, 3);
    let l;
    do { l = names.map(() => int(r, 0, 3)); } while (l.filter((x) => x === Math.max(...l)).length > 1);
    const t = pick(r, [0.5, 2]), top = l.indexOf(Math.max(...l)), ls = l.map((x) => x / t), e = ls.map(Math.exp), p = softmax(ls);
    return { kind: 'num', topic: 'Temperature', sec: 'readout', data: { l, t },
      q: ['Only three tokens can come next. Their logits are: ' + names.map((w, i) => tk(w) + ' ' + n(l[i])).join(', ') + '.',
        'Which probability does ' + tk(names[top]) + ' get at temperature ' + n(t) + '? Give two decimals.'],
      fields: [{ label: 'probability of ' + names[top], ans: p[top] }],
      why: ['Temperature divides every logit before the softmax: ' + l.map((x) => n(x) + ' ∕ ' + n(t) + ' = ' + n(x / t)).join(', ') + '.',
        'Softmax: ' + ls.map((x, i) => 'e<sup>' + n(x) + '</sup> = ' + f(e[i])).join(', ') + '; sum ' + f(sum(e)) + '. ' + f(e[top]) + ' ∕ ' + f(sum(e)) + ' = <b>' + f(p[top]) + '</b>.',
        t < 1 ? 'A temperature below 1 stretches the logits apart, so the likeliest token gains.' : 'A temperature above 1 pulls the logits together, so the probabilities even out.'] };
  };

  const DIST = [[40, 25, 20, 10, 5], [50, 20, 15, 10, 5], [35, 30, 20, 10, 5], [60, 20, 10, 6, 4], [45, 25, 15, 10, 5], [30, 25, 20, 15, 10]];
  T.topk = (r) => {
    const names = shuffle(r, ['tea', 'coffee', 'milk', 'juice', 'water']), d = pick(r, DIST), k = pick(r, [2, 3]);
    const order = shuffle(r, [0, 1, 2, 3, 4]);                    // the bars are not sorted for you
    const kept = sum(d.slice(0, k));
    return { kind: 'num', figure: true, topic: 'Top-k', sec: 'readout', data: { d, k },
      q: ['The bars show the model’s probabilities for the next token.', { bars: order.map((i) => [names[i], d[i] / 100]) },
        'The next token is drawn with top-k, k = ' + k + '. Which probability does ' + tk(names[0]) + ' then have? Give two decimals.'],
      fields: [{ label: 'probability of ' + names[0], ans: d[0] / kept }],
      why: ['Top-k keeps the ' + k + ' likeliest tokens: ' + names.slice(0, k).map((w, i) => tk(w) + ' ' + f(d[i] / 100)).join(', ') + '. Together they have ' + f(kept / 100) + '.',
        'The kept tokens share the whole probability, so each is divided by that total: ' + f(d[0] / 100) + ' ∕ ' + f(kept / 100) + ' = <b>' + f(d[0] / kept) + '</b>.'] };
  };
  T.topp = (r) => {
    const names = shuffle(r, ['tea', 'coffee', 'milk', 'juice', 'water']), d = pick(r, DIST);
    const cum = d.map((_, i) => sum(d.slice(0, i + 1)));
    const p = pick(r, [60, 72, 83, 92].filter((x) => !cum.includes(x)));
    const count = cum.findIndex((c) => c >= p) + 1;
    const order = shuffle(r, [0, 1, 2, 3, 4]);
    return { kind: 'num', figure: true, topic: 'Top-p', sec: 'readout', data: { d, p },
      q: ['The bars show the model’s probabilities for the next token.', { bars: order.map((i) => [names[i], d[i] / 100]) },
        'The next token is drawn with top-p, p = ' + f(p / 100) + '. How many different tokens can be drawn?'],
      fields: [{ label: 'number of tokens', ans: count, tol: 0 }],
      why: ['Top-p goes down the list from the likeliest token and stops as soon as the probabilities add up to at least p.',
        'Running total: ' + cum.slice(0, count).map((c, i) => tk(names[i]) + ' ' + f(c / 100)).join(', ') + '. ' + f(cum[count - 1] / 100) + ' is the first total that reaches ' + f(p / 100) + ', so <b>' + count + '</b> tokens stay.'] };
  };

  T.count = (r) => {
    const N = int(r, 4, 9), dk = pick(r, [8, 16, 64]), v = int(r, 0, 2);
    const base = { kind: 'num', topic: 'How large the tables are', sec: 'paper', data: { N, dk, v } };
    if (v === 0) return Object.assign(base, {
      q: ['A decoder reads a prompt of ' + N + ' tokens. How many attention weights in one head can be different from zero?'],
      fields: [{ label: 'number of weights', ans: N * (N + 1) / 2, tol: 0 }],
      why: ['With a causal mask, token 1 can read 1 token, token 2 can read 2, and so on up to token ' + N + '.', Array.from({ length: N }, (_, i) => i + 1).join(' + ') + ' = <b>' + (N * (N + 1) / 2) + '</b>. The other ' + (N * (N - 1) / 2) + ' cells of the ' + N + ' × ' + N + ' table lie in the future and are 0.'] });
    if (v === 1) return Object.assign(base, {
      q: ['A prompt has ' + N + ' tokens. In one head, queries and keys are vectors of ' + dk + ' numbers. How many rows and how many columns has the table Q·K<sup>T</sup>?'],
      fields: [{ label: 'rows', ans: N, tol: 0 }, { label: 'columns', ans: N, tol: 0 }],
      why: ['Q has one row per token: ' + N + ' × ' + dk + '. K<sup>T</sup> is K on its side: ' + dk + ' × ' + N + '.', 'A product of a ' + N + ' × ' + dk + ' and a ' + dk + ' × ' + N + ' table is <b>' + N + ' × ' + N + '</b>: one score for every pair of tokens. The length of the vectors, ' + dk + ', drops out.'] });
    return Object.assign(base, {
      q: ['A prompt has ' + N + ' tokens. In one head, value vectors have ' + dk + ' numbers. How many numbers are there in the head’s output Z for the whole prompt?'],
      fields: [{ label: 'numbers in Z', ans: N * dk, tol: 0 }],
      why: ['Z = A·V. A is ' + N + ' × ' + N + ' and V is ' + N + ' × ' + dk + ', so Z is ' + N + ' × ' + dk + ': one vector of ' + dk + ' numbers for each of the ' + N + ' tokens.', N + ' · ' + dk + ' = <b>' + (N * dk) + '</b>.'] });
  };

  T.loss = (r) => {
    const p = pick(r, [0.9, 0.8, 0.5, 0.25, 0.2, 0.1, 0.05, 0.02]);
    return { kind: 'num', topic: 'Loss at one position', sec: 'training', data: { p },
      q: ['During training, the model gives the token that really comes next a probability of ' + n(p) + '. What is the loss at this position? Use the natural logarithm and give two decimals.'],
      fields: [{ label: 'loss', ans: -Math.log(p) }],
      why: ['The loss is minus the logarithm of the probability given to the right token: −ln(' + n(p) + ') = <b>' + f(-Math.log(p)) + '</b>.',
        'A probability of 1 would give a loss of 0. The smaller the probability, the larger the loss.', xl('=-LN(' + String(p) + ')')] };
  };

  T.cosine = (r) => {
    const pool = [[3, 4], [4, 3], [-3, 4], [4, -3], [0, 5], [5, 0], [6, 8], [8, 6], [5, 12], [12, 5], [-4, 3]];
    let a, c;
    do { a = pick(r, pool); c = pick(r, pool); } while (a === c || a[0] * c[1] === a[1] * c[0]);
    const la = Math.hypot(a[0], a[1]), lc = Math.hypot(c[0], c[1]), cs = dot(a, c) / (la * lc);
    return { kind: 'num', topic: 'Cosine similarity', sec: 'vectors', data: { a, c },
      q: ['Two tokens have the embeddings a = ' + vt(a) + ' and b = ' + vt(c) + '. What is their cosine similarity? Give two decimals.'],
      fields: [{ label: 'cosine similarity', ans: cs }],
      why: ['Dot product: ' + prod(a, c) + ' = ' + n(dot(a, c)) + '.', 'Lengths: √(' + n(a[0] * a[0]) + ' + ' + n(a[1] * a[1]) + ') = ' + n(la) + ' and √(' + n(c[0] * c[0]) + ' + ' + n(c[1] * c[1]) + ') = ' + n(lc) + '.',
        'Cosine similarity is the dot product divided by both lengths: ' + n(dot(a, c)) + ' ∕ (' + n(la) + ' · ' + n(lc) + ') = <b>' + f(cs) + '</b>.'] };
  };

  T.resid = (r) => {
    const x = vec2(r, -2, 3), a = [int(r, -4, 4) / 2, int(r, -4, 4) / 2], m = [int(r, -4, 4) / 2, int(r, -4, 4) / 2];
    return { kind: 'num', topic: 'The residual stream', sec: 'stream', data: { x, a, m },
      q: ['A token’s vector in the stream is x = ' + vt(x) + ' when it enters a layer. In this layer, attention delivers ' + vt(a) + ' for the token and the MLP delivers ' + vt(m) + '.',
        'What is the token’s vector when it leaves the layer?'],
      fields: [{ label: '1st number', ans: x[0] + a[0] + m[0] }, { label: '2nd number', ans: x[1] + a[1] + m[1] }],
      why: ['Neither part replaces the vector. Each result is added to what is already in the stream.',
        vt(x) + ' + ' + vt(a) + ' + ' + vt(m) + ' = <b>' + vt([x[0] + a[0] + m[0], x[1] + a[1] + m[1]]) + '</b>'] };
  };

  // -------------------------------------------------- one right option
  const single = (topic, sec, q, right, wrong, why) => (r) => ({ kind: 'single', topic, sec, q: [q], why: [why],
    options: shuffle(r, [[right, true]].concat(wrong.map((w) => [w, false]))).map(([t, ok]) => ({ t, ok })) });
  T.s_mask = single('Causal mask', 'attention', 'What does the causal mask do in the attention of a decoder?',
    'It stops every token from reading the tokens that come after it.',
    ['It hides the tokens that the model finds unimportant.', 'It stops a token from reading itself.', 'It makes later positions available before the softmax.'],
    'The scores of later positions are set to −∞ before the softmax, so their weights become 0. During training this keeps a token from copying the answer.');
  T.s_learned = single('What is learned', 'paper', 'Which of these are learned in training and then stay the same for every prompt?',
    'The tables W<sub>Q</sub>, W<sub>K</sub> and W<sub>V</sub>',
    ['The attention weights', 'The scores Q·K<sup>T</sup>', 'The query, key and value vectors of the tokens'],
    'Only the W tables are parameters. Queries, keys, values, scores and weights are all worked out from them and from the text, new for every prompt.');
  T.s_what = single('Weighted sum', 'attention', 'The output of an attention head is a weighted sum. A weighted sum of what?',
    'The value vectors of the tokens the reader may read',
    ['The key vectors of the tokens the reader may read', 'The query vectors of all tokens', 'The attention weights of all heads'],
    'Queries and keys only decide the weights. What is multiplied by the weights and added up is the values.');
  T.s_final = single('The last softmax', 'readout', 'What does the softmax at the very end of the model produce?',
    'A probability for every token in the vocabulary',
    ['The attention weights of the last layer', 'The next token', 'One vector for every token of the prompt'],
    'The final vector of the last position is turned into one logit per vocabulary token, and softmax makes probabilities of them. Choosing a token from those is a separate step.');
  T.s_order = single('Word order', 'vectors', 'Attention treats the tokens it reads as a bag. Where does the model get the order of the words from?',
    'From position information that is added to the token vectors',
    ['From the unembedding, which numbers the tokens', 'From the MLP, which counts the tokens', 'From the tokeniser, which sorts the tokens'],
    'Without position information, “Kari likes milk” and “milk likes Kari” would look the same to attention. So a signal that depends on the position is added to every token’s vector before the first layer.');
  T.s_move = single('Parts of a block', 'machine', 'Which part of a transformer block moves information from one token position to another?',
    'Attention', ['The MLP (feed-forward network)', 'Layer normalisation', 'The residual connection'],
    'The MLP, layer normalisation and the residual connection all work on one position at a time. Attention is the only step in which positions exchange anything.');
  T.s_dk = single('The formula', 'paper', 'In softmax( Q·K<sup>T</sup> ∕ √d<sub>k</sub> ), what is d<sub>k</sub>?',
    'How many numbers a query or key vector has', ['How many tokens the prompt has', 'How many heads the layer has', 'How many tokens the vocabulary has'],
    'A dot product over more numbers tends to be larger. Dividing by the square root of the vector length keeps the scores in a range where softmax does not put everything on one token.');
  T.s_temp = single('Temperature', 'readout', 'What happens as the temperature goes towards 0?',
    'The likeliest token is chosen almost every time.', ['All tokens become equally likely.', 'The model stops after one token.', 'The model knows more facts.'],
    'Dividing the logits by a small number stretches them apart, so softmax puts nearly all the probability on the largest. Temperature changes how a choice is made, not what the model knows.');
  T.s_resid = single('Residual connection', 'stream', 'What does the residual connection do with the result of attention or of the MLP?',
    'It adds the result to the vector that is already in the stream.', ['It replaces the vector in the stream by the result.', 'It normalises the result.', 'It sends the result to the next token position.'],
    'The stream carries each token’s vector upwards. Every part reads from it and adds its contribution; nothing is overwritten.');
  T.s_square = single('Cost of attention', 'attention', 'A prompt is made twice as long. Roughly how does the number of scores one head computes change?',
    'It becomes four times as large.', ['It doubles.', 'It stays the same.', 'It grows by the square root of two.'],
    'Every token is compared with every token it may read, so the table Q·K<sup>T</sup> has N × N cells. Twice the N gives four times the cells.');

  // ------------------------------------------- several right options
  const POOLS = {
    m_qkv: ['Query, key and value', 'paper', 'Which statements about queries, keys and values are right?', [
      ['A token’s query is compared with the key of every token it is allowed to read.', 1],
      ['The output of a head for one token is a weighted sum of value vectors.', 1],
      ['One token has a query, a key and a value, made from the same vector with three different learned tables.', 1],
      ['Queries and keys decide the weights; the values are what the weights are applied to.', 1],
      ['The key vectors are what gets added up into the output.', 0, 'The values are added up, not the keys.'],
      ['Softmax turns the value vectors into probabilities over the vocabulary.', 0, 'Inside attention, softmax turns a row of scores into weights. It does not touch the values.'],
      ['The causal mask makes later positions available before the softmax.', 0, 'The mask removes later positions.'],
      ['Query, key and value are three names for the same vector.', 0, 'They come from three different tables and are in general different.'],
      ['The attention weights are stored in the model after training.', 0, 'The weights are computed anew for every prompt. The W tables are what is stored.']]],
    m_matrix: ['The attention matrix', 'attention', 'Which statements about the attention matrix of one head in a decoder are right?', [
      ['Every weight above the diagonal is 0.', 1],
      ['Row i shows where token i reads from.', 1],
      ['Every row adds up to 1.', 1],
      ['The first token puts all its weight on itself.', 1],
      ['Every column adds up to 1.', 0, 'A column is one token being read. It can be read by many readers or by none.'],
      ['It is symmetric: if one token reads another, the other reads it back just as much.', 0, 'With a causal mask the earlier token cannot read the later one at all.'],
      ['Once the model is trained, the matrix is the same for every prompt.', 0, 'It is worked out from the tokens of the prompt each time.'],
      ['It has one row for every token in the vocabulary.', 0, 'It has one row and one column for every token of the prompt.']]],
    m_heads: ['Several heads', 'paper', 'Which statements about the heads of one layer are right?', [
      ['Each head has its own W<sub>Q</sub>, W<sub>K</sub> and W<sub>V</sub>.', 1],
      ['For each token, the outputs of the heads are joined end to end and multiplied by W<sub>O</sub>.', 1],
      ['Two heads can put their weight on different tokens for the same reader.', 1],
      ['All heads of a layer read the same input vectors.', 1],
      ['The heads work one after another, each reading the output of the one before.', 0, 'The heads of a layer work side by side on the same input. Layers come one after another.'],
      ['Each head reads its own part of the prompt: the first head the first half, the second the rest.', 0, 'Every head can read every token the mask allows.'],
      ['More heads let the model read a longer prompt.', 0, 'The length a model can read is set by its position information and its cost, not by the number of heads.'],
      ['All heads of a layer end up with the same attention weights.', 0, 'They have different learned tables, so they attend differently.']]],
    m_mlp: ['The MLP', 'mlp', 'Which statements about the MLP (feed-forward network) in a transformer block are right?', [
      ['It works on each token position separately.', 1],
      ['It uses the same learned numbers at every position.', 1],
      ['It contains a non-linearity.', 1],
      ['Its result is added to the vector in the stream.', 1],
      ['It moves information from one position to another.', 0, 'Only attention does that.'],
      ['It has no learned numbers of its own.', 0, 'Most of the weights of a transformer are in its MLPs.'],
      ['Its result replaces the vector in the stream.', 0, 'The result is added; nothing in the stream is overwritten.'],
      ['It is applied once, after the last layer.', 0, 'Every block has its own MLP.']]],
    m_gen: ['Writing text', 'readout', 'Which statements about how a language model writes text are right?', [
      ['At each step it gives a probability to every token in its vocabulary.', 1],
      ['Text is made one token at a time: draw a token, append it, run the model again.', 1],
      ['A temperature below 1 makes the likeliest token more likely still.', 1],
      ['Top-k keeps the k likeliest tokens and shares the probability among them.', 1],
      ['A higher temperature makes the text more predictable.', 0, 'A higher temperature evens the probabilities out, so unlikely tokens are drawn more often.'],
      ['The model always outputs the most probable token.', 0, 'Only if it is set up that way. Normally a token is drawn at random according to the probabilities.'],
      ['Changing the temperature changes the weights of the model.', 0, 'Temperature only rescales the logits when a token is chosen.'],
      ['Top-p keeps the same number of tokens whatever their probabilities.', 0, 'Top-p keeps as many tokens as it takes to reach the probability p. That number changes from step to step.']]],
    m_ctx: ['Prompt and weights', 'rag', 'Which statements about text in the prompt and knowledge in the weights are right?', [
      ['Text in the prompt can change the answer without changing a single weight.', 1],
      ['What a model learned in training can be out of date when the model is used.', 1],
      ['With retrieval, the retrieved text is put into the prompt, where attention can read it.', 1],
      ['A model can give a fluent answer that is wrong.', 1],
      ['With retrieval, the retrieved documents update the weights before the answer is written.', 0, 'Nothing is updated. The documents are only read, as part of the prompt.'],
      ['A source reference next to an answer proves that the source supports the answer.', 0, 'A reference can be attached to a claim the source does not make. It has to be checked.'],
      ['A retrieved passage guarantees a correct answer.', 0, 'The model can still ignore or misread the passage, or the passage can be wrong.'],
      ['Every prompt a model reads changes its weights a little.', 0, 'Weights change in training. Reading a prompt changes nothing in the model.']]],
  };
  for (const id in POOLS) {
    const [topic, sec, q, pool] = POOLS[id];
    T[id] = (r) => {
      const nt = int(r, 2, 3);
      const opts = shuffle(r, shuffle(r, pool.filter((s) => s[1])).slice(0, nt).concat(shuffle(r, pool.filter((s) => !s[1])).slice(0, 5 - nt)));
      return { kind: 'multi', topic, sec, q: [q + ' Tick all that are right.'], options: opts.map(([t, ok, why]) => ({ t, ok: !!ok, why: why || '' })), why: [] };
    };
  }

  // ------------------------------------------------------------ order
  const order = (topic, sec, q, items, why) => () => ({ kind: 'order', topic, sec, q: [q], items, why: [why] });
  T.o_head = order('Order inside a head', 'paper', 'Put the steps by which one attention head computes its output in the right order.',
    ['Make Q, K and V from the token vectors with the learned tables.', 'Take the dot product of every query with every key and divide by √d<sub>k</sub>.', 'Add the causal mask.', 'Apply softmax to each row.', 'Multiply the attention matrix by V.'],
    'Read the formula from the inside out: softmax( Q·K<sup>T</sup> ∕ √d<sub>k</sub> + M ) · V. The mask has to come before the softmax, or the future would get a share of the weight.');
  T.o_model = order('From prompt to next token', 'machine', 'Put the steps from a prompt to its next token in the right order.',
    ['Split the text into tokens.', 'Replace every token by its vector and add position information.', 'Run the layers: attention and MLP, each adding to the stream.', 'Turn the final vector of the last position into one logit per vocabulary token.', 'Apply softmax to the logits.', 'Draw one token and append it to the text.'],
    'Tokens, vectors, layers, logits, probabilities, choice. Then the whole thing runs again with the longer text.');
  T.o_block = order('Order inside a block', 'stream', 'Put what happens to a token’s vector in one block of this page’s model in the right order.',
    ['Layer normalisation, then attention reads from the positions it may read.', 'The result of attention is added to the stream.', 'Layer normalisation, then the MLP works on this position alone.', 'The result of the MLP is added to the stream.'],
    'Attention first, MLP second, and each result is added to the stream before the next part reads from it. In this model, as in GPT-2, the normalisation comes before each part.');

  // ------------------------------------------------------------ match
  const match = (topic, sec, q, pairs, take, why) => (r) => ({ kind: 'match', topic, sec, q: [q], pairs: shuffle(r, pairs).slice(0, take), why: [why] });
  T.x_parts = match('Parts and what they do', 'machine', 'Pair each part of a transformer with what it does.', [
    ['Attention', 'fetches and mixes information from the positions a token may read'],
    ['MLP (feed-forward network)', 'reworks each position on its own, with learned tables and a non-linearity'],
    ['Residual connection', 'carries the vector on unchanged and adds a part’s result to it'],
    ['Layer normalisation', 'rescales a vector before the next part works on it'],
    ['Embedding', 'replaces a token by its learned vector'],
    ['Unembedding', 'turns the final vector into one score for every token in the vocabulary']], 4,
    'Attention is the only part that connects positions. The MLP and the normalisation work on one position at a time, and the residual connection is what makes every part add to the stream instead of overwriting it.');
  T.x_roles = match('Query, key, value, weight', 'attention', 'Pair each term with what it stands for.', [
    ['Query', 'what the reading token is looking for'],
    ['Key', 'what a token can be found by'],
    ['Value', 'what a token hands over when it is read'],
    ['Attention weight', 'how large a share of one token’s value the reader takes']], 4,
    'The query of the reader is compared with every key. The comparison gives the weights, and the weights are applied to the values.');
  T.x_knobs = match('Choosing the next token', 'readout', 'Pair each setting with what it does.', [
    ['Temperature', 'divides every logit by a number before the softmax'],
    ['Top-k', 'keeps a fixed number of the likeliest tokens'],
    ['Top-p', 'keeps the likeliest tokens until their probabilities add up to a set amount'],
    ['Greedy decoding', 'always takes the likeliest token']], 4,
    'All four act after the model has produced its logits. None of them changes what the model has learned.');
  T.x_shapes = (r) => {
    const N = pick(r, [5, 6, 7]), [d, dk] = pick(r, [[48, 24], [768, 64], [16, 8]]);
    return { kind: 'match', topic: 'Sizes of the tables', sec: 'paper',
      q: ['A prompt has ' + N + ' tokens. Each token’s vector in the stream has ' + d + ' numbers, and in the head we look at, queries and keys have ' + dk + '. Pair each table with its size (rows × columns).'],
      pairs: [['X', N + ' × ' + d], ['W<sub>Q</sub>', d + ' × ' + dk], ['Q', N + ' × ' + dk], ['Q·K<sup>T</sup>', N + ' × ' + N]],
      why: ['Tokens are rows. X·W<sub>Q</sub> must give one query of ' + dk + ' numbers per token, so W<sub>Q</sub> is ' + d + ' × ' + dk + ' and Q is ' + N + ' × ' + dk + '. Q·K<sup>T</sup> has one score for every pair of tokens: ' + N + ' × ' + N + '.'] };
  };

  // ---------------------------------------------------- reading a figure
  /** A causal attention matrix with two decimals whose rows add up to exactly 1. */
  function randomA(r, N) {
    return Array.from({ length: N }, (_, i) => {
      const raw = Array.from({ length: i + 1 }, () => Math.exp(r() * 3));
      const cents = raw.map((x) => Math.round(x / sum(raw) * 100));
      cents[cents.indexOf(Math.max(...cents))] += 100 - sum(cents);
      return Array.from({ length: N }, (_, j) => (j <= i ? cents[j] / 100 : 0));
    });
  }
  T.f_read = (r) => {
    const toks = pick(r, SENT4), N = 4, i = int(r, 2, 3);
    let A, top;
    do { A = randomA(r, N); top = A[i].indexOf(Math.max(...A[i])); } while (A[i].filter((x) => x > A[i][top] - 0.08).length > 1 || A.some((row) => row.some((x, j) => x < 0)));
    return { kind: 'single', figure: true, topic: 'Reading an attention matrix', sec: 'attention', data: { A, i },
      q: ['The attention matrix of one head for ' + tk(toks.join(' ')) + ':', { mat: A, rows: toks, cols: toks, name: 'A', heat: true }, 'Which token does ' + tk(toks[i]) + ' take the most from?'],
      options: toks.map((w, j) => ({ t: tk(w), ok: j === top })),
      why: ['Rows are readers. Find the row of ' + tk(toks[i]) + ' and look along it: the largest weight, ' + f(A[i][top]) + ', is in the column of ' + tk(toks[top]) + '. Looking down a column instead tells you who reads a token, which is a different question.'] };
  };
  T.f_fault = (r) => {
    const toks = pick(r, SENT), N = 3, A = randomA(r, N), kind = pick(r, ['future', 'sum', 'neg', 'none', 'future', 'sum']);
    let bad = -1, why;
    if (kind === 'future') { bad = int(r, 0, 1); const j = bad + 1, src = A[bad].indexOf(Math.max(...A[bad])); A[bad][src] = Math.round((A[bad][src] - 0.2) * 100) / 100; A[bad][j] = 0.2;
      why = 'The row of ' + tk(toks[bad]) + ' has a weight on ' + tk(toks[j]) + ', which comes later. With a causal mask that weight has to be 0.'; }
    else if (kind === 'sum') { bad = int(r, 1, 2); const j = A[bad].indexOf(Math.max(...A[bad])); A[bad][j] = Math.round((A[bad][j] + pick(r, [0.2, -0.2, 0.3])) * 100) / 100;
      why = 'The row of ' + tk(toks[bad]) + ' adds up to ' + f(sum(A[bad])) + '. Softmax always gives a row that adds up to 1.'; }
    else if (kind === 'neg') { bad = 2; const j = A[bad].indexOf(Math.min(...A[bad])), k = A[bad].indexOf(Math.max(...A[bad])); const m = A[bad][j] + 0.1; A[bad][k] = Math.round((A[bad][k] + m) * 100) / 100; A[bad][j] = -0.1;
      why = 'The row of ' + tk(toks[bad]) + ' has a negative weight. Softmax gives e to the power of something, divided by a positive sum, and that is never negative.'; }
    else why = 'Nothing above the diagonal, no negative weight, and every row adds up to 1. This is a possible attention matrix.';
    return { kind: 'single', figure: true, topic: 'Is this an attention matrix?', sec: 'paper', data: { A, bad },
      q: ['Someone claims this is the attention matrix of one head in a decoder, for ' + tk(toks.join(' ')) + ':', { mat: A, rows: toks, cols: toks, name: 'A', heat: true }, 'Which row cannot be right?'],
      options: toks.map((w, i) => ({ t: 'The row of ' + tk(w), ok: i === bad })).concat([{ t: 'None. Every row is possible.', ok: bad < 0 }]),
      why: [why] };
  };
  T.f_block = (r) => {
    const parts = [['A', 'attention', 'A is the only box that also receives the vectors of other tokens. Attention is the one part in which token positions exchange information.'],
      ['B', 'the MLP (feed-forward network)', 'B receives nothing but this token’s own vector. The MLP reworks every position separately. A cannot be the MLP, because it also reads the tokens before.'],
      ['C', 'the residual connection', 'The line runs straight past a part and meets that part’s result at a plus sign. That is the residual connection: the old vector is carried on and the result is added to it.']];
    const k = int(r, 0, 2);
    return { kind: 'single', figure: true, topic: 'Reading a block diagram', sec: 'machine', data: { k },
      q: ['One transformer block, drawn for a single token. Its vector travels upwards.', { block: true }, 'Which letter marks ' + parts[k][1] + '?'],
      options: parts.map((p, i) => ({ t: p[0], ok: i === k })), fixed: true,
      why: [parts[k][2]] };
  };

  // ------------------------------------------------------------- sets
  const IDS = Object.keys(T);
  const BANK = {
    num: ['wsum', 'score', 'softmax', 'mask', 'project', 'chain', 'temp', 'topk', 'topp', 'count', 'loss', 'cosine', 'resid'],
    single: IDS.filter((k) => k.startsWith('s_')), multi: IDS.filter((k) => k.startsWith('m_')),
    order: IDS.filter((k) => k.startsWith('o_')), match: IDS.filter((k) => k.startsWith('x_')), fig: IDS.filter((k) => k.startsWith('f_')),
  };
  const MODES = {
    mixed: { label: 'Mixed set', take: [['num', 5], ['multi', 2], ['single', 2], ['order', 1], ['match', 1], ['fig', 1]] },
    calc: { label: 'Only calculations', take: [['num', 8]] },
    concept: { label: 'Only concepts', take: [['multi', 3], ['single', 2], ['order', 1], ['match', 1], ['fig', 1]] },
  };
  const CORE = ['wsum', 'softmax', 'mask'];     // every set with calculations has these three
  function make(id, seed) {
    const t = T[id](P.rng(seed));
    t.id = id; t.seed = seed;
    if (t.kind === 'order') t.shown = shuffleNotSorted(P.rng(seed + 7), t.items.map((_, i) => i));
    if (t.kind === 'match') t.right = shuffle(P.rng(seed + 7), t.pairs.map((_, i) => i));
    return t;
  }
  function shuffleNotSorted(r, a) { let s; do { s = shuffle(r, a); } while (s.every((x, i) => x === a[i])); return s; }
  /** The task ids of a fresh set, calculations and concepts interleaved. */
  function plan(mode, r) {
    const ids = [];
    for (const [kind, k] of MODES[mode].take) {
      let pool = shuffle(r, BANK[kind]);
      if (kind === 'num') pool = CORE.concat(pool.filter((x) => !CORE.includes(x)));
      ids.push(...pool.slice(0, k));
    }
    const nums = shuffle(r, ids.filter((id) => BANK.num.includes(id))), rest = shuffle(r, ids.filter((id) => !BANK.num.includes(id)));
    const out = [];
    while (nums.length || rest.length) { if (nums.length) out.push(nums.shift()); if (rest.length) out.push(rest.shift()); }
    return out;
  }

  // ----------------------------------------------------------- marking
  const parseNum = (s) => { const t = String(s == null ? '' : s).trim().replace(/\s+/g, '').replace('−', '-').replace(',', '.'); return t === '' ? NaN : Number(t); };
  /** Points for an answer, between 0 and 1, and what was right. */
  function grade(t, ans) {
    if (t.kind === 'num') {
      const ok = t.fields.map((fl, i) => { const x = parseNum(ans[i]); return Number.isFinite(x) && Math.abs(x - fl.ans) <= (fl.tol == null ? 0.011 : fl.tol) + 1e-9; });
      return { score: ok.filter(Boolean).length / ok.length, ok };
    }
    if (t.kind === 'single') return { score: ans != null && t.options[ans] && t.options[ans].ok ? 1 : 0 };
    if (t.kind === 'multi') {
      const right = t.options.filter((o, i) => o.ok && ans.includes(i)).length, wrong = t.options.filter((o, i) => !o.ok && ans.includes(i)).length;
      return { score: Math.max(0, right - wrong) / t.options.filter((o) => o.ok).length, right, wrong };
    }
    if (t.kind === 'order') { const ok = ans.map((x, i) => x === i); return { score: ok.filter(Boolean).length / ok.length, ok }; }
    const ok = t.pairs.map((_, i) => ans[i] === i);
    return { score: ok.filter(Boolean).length / ok.length, ok };
  }

  return { T, BANK, MODES, make, plan, grade, parseNum, fmt: { f, n, vt } };
})();
if (typeof module !== 'undefined') module.exports = Quiz;
