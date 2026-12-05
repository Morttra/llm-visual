/* ---------------------------------------------------------------------------
   Section "Before the transformer", second half: one training example of
   skip-gram with negative sampling worked by hand, and a small word2vec that
   trains in the page.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, figure } = App;
  const C = Classic, P = Paper, { sheet, table, num, T, calc, title, no, B } = App.cl;
  const vt = (v, d = 2) => '(' + v.map((x) => num(x, d)).join(', ') + ')';
  const fac = (x, d) => (x < 0 ? '(' + num(x, d) + ')' : num(x, d));
  const prod = (a, b, d = 2) => a.map((x, i) => fac(x, d) + '·' + fac(b[i], d)).join(' + ');

  // ======================================================================
  // skip-gram with negative sampling: one example by hand
  // ======================================================================
  const SENT = ['Kari', 'likes', 'milk', 'and', 'Ola', 'likes', 'juice'];
  const TYPES = ['Kari', 'likes', 'milk', 'and', 'Ola', 'juice'];
  const W0 = [[0.5, 1], [1, 1], [1, 0.5], [-0.5, 0.5], [0.5, -1], [-1, 0.5]];      // each word as a target
  const C0 = [[-0.5, 1], [0.5, 1], [1, -1], [0, 0.5], [1, -0.5], [-1, 1]];         // each word as a context
  figure('fig-skipgram', (root) => {
    const body = $('.fig-body', root);
    const copy = (M) => M.map((r) => r.slice());
    let t = 2, L = 2, ci = 1, negs = [4, 5], W = copy(W0), Cx = copy(C0), lr = 0.5, row = 0, done = 0, rnd = P.rng(11);
    const id = (pos) => TYPES.indexOf(SENT[pos]);
    const around = () => SENT.map((_, p) => p).filter((p) => p !== t && Math.abs(p - t) <= L);
    const counts = TYPES.map((w) => SENT.filter((x) => x === w).length);
    function redraw() {                       // new noise words: drawn in proportion to count^0.75, never the target or the true neighbour
      const p = C.noise(counts), out = [];
      for (let guard = 0; out.length < 2 && guard < 500; guard++) { let x = rnd(), j = 0; while (j < p.length - 1 && x > p[j]) { x -= p[j]; j++; } if (j !== id(t) && j !== id(ci) && !out.includes(j)) out.push(j); }
      negs = out.length === 2 ? out : TYPES.map((_, j) => j).filter((j) => j !== id(t) && j !== id(ci)).slice(0, 2);
    }
    const top = el('div', { class: 'pp-top' });
    const STEPS = [
      ['Window', () => ['Skip-gram learns from running text and nothing else. Take one word as the target. The words within L places of it are its context words. Each (target, context) pair is a positive example: these two words were seen together.']],
      ['Noise words', () => ['The model must also learn what does not belong together. For each positive pair, k other words are drawn at random from the vocabulary: negative sampling (', no('negativ sampling'), '). Here k = 2. The task is now a yes-or-no question: is this word a real neighbour of the target?']],
      ['Probability', () => ['Each word has two vectors: one for when it is the target (w) and one for when it is a context word (c). The model’s answer is the sigmoid of their dot product, σ(c·w) = 1 ∕ (1 + e', el('sup', { text: '−c·w' }), '). A large dot product gives a probability near 1.']],
      ['Loss', () => ['The loss is small when the true pair gets a probability near 1 and every noise pair one near 0: L = −ln σ(c', el('sub', { text: 'pos' }), '·w) − Σ ln σ(−c', el('sub', { text: 'neg' }), '·w). Note that σ(−x) = 1 − σ(x).']],
      ['Update', () => ['Gradient descent moves every vector a small step in the direction that lowers the loss. The target and its true neighbour are pulled towards each other, and the noise words are pushed away from the target. The learning rate η sets the size of the step.']],
    ];
    const S = sheet(body, top, STEPS, (step, eq) => {
      const win = around();
      if (!win.includes(ci)) ci = win[0];
      if (negs.includes(id(t)) || negs.includes(id(ci))) redraw();
      const w = W[id(t)], cp = Cx[id(ci)], cn = negs.map((j) => Cx[j]);
      const others = [[SENT[ci], cp, true]].concat(negs.map((j, i) => [TYPES[j], cn[i], false]));
      const dots = others.map((o) => C.dot(o[1], w)), sig = dots.map(C.sigmoid), a = [];
      let fig = null, xl = null;
      clear(top).append(
        el('div', null, el('div', { class: 'fig-h', text: 'Target word' }), el('div', { style: { height: '6px' } }),
          el('div', { class: 'tokrow' }, SENT.map((word, p) => App.tok(word, { button: true, cls: p === t ? 'reader' : win.includes(p) ? 'ctx' : '', label: word + ', make this the target', onclick: () => { t = p; row = 0; S.draw(); } })))),
        el('div', { class: 'pp-actions' },
          el('div', { class: 'seg', role: 'group', 'aria-label': 'Window size L' }, [1, 2, 3].map((v) => el('button', { type: 'button', 'aria-pressed': L === v ? 'true' : 'false', data: { pk: 'L' + v }, onclick: () => { L = v; S.draw('L' + v); }, text: 'L = ' + v }))),
          el('button', { type: 'button', class: 'btn small', text: 'Start again', onclick: () => { W = copy(W0); Cx = copy(C0); t = 2; L = 2; ci = 1; negs = [4, 5]; done = 0; row = 0; S.draw(); } })));
      const plane = (extra) => el('div', { class: 'pp-fig' }, App.plane([{ v: w, cls: 'q', label: SENT[t], strong: true }].concat(others.map((o, i) => ({ v: o[1], cls: 'k', label: o[0] + (o[2] ? ' ✓' : ''), strong: o[2], dim: !o[2] })), extra || []),
        { label: 'The target vector and the three context vectors as arrows.' }),
        el('p', { class: 'pp-cap' }, 'Blue: ', T(SENT[t]), ' as a target. Orange: the other words as contexts; ✓ marks the true neighbour. An arrow that points the same way as the blue one has a large dot product with it.'));
      if (step === 0) {
        const all = C.pairs(SENT.length, L);
        eq.append(el('div', { class: 'fig-h', text: 'The context words of “' + SENT[t] + '” with L = ' + L + ' (press one to work with that pair)' }), el('div', { style: { height: '6px' } }),
          el('div', { class: 'tokrow' }, win.map((p) => App.tok(SENT[p], { button: true, cls: p === ci ? 'ctx picked' : 'ctx', label: SENT[p] + ', work with this pair', onclick: () => { ci = p; S.draw(); } }))));
        a.push(title('Positive pairs for this target'), el('p', null, win.map((p, i) => [i ? ', ' : '', '(' + SENT[t] + ', ' + SENT[p] + ')'])),
          el('p', null, 'Moving the target along the whole sentence of ' + SENT.length + ' words gives ', B(String(all.length)), ' pairs with L = ' + L + '. Words near the ends have fewer neighbours.'),
          el('p', { class: 'muted', text: 'No labels were needed: the text itself says which words occur together. That is why this is called self-supervised learning.' }));
      } else if (step === 1) {
        eq.append(table({ corner: 'target', cols: ['other word', 'real neighbour?', 'label'], rows: others.map(() => T(SENT[t])),
          cell: (i, j) => ({ text: j === 0 ? others[i][0] : j === 1 ? (others[i][2] ? 'yes, from the window' : 'no, drawn at random') : (others[i][2] ? '1' : '0'), cls: 'txt' }) }),
          el('div', { style: { height: '10px' } }), el('button', { type: 'button', class: 'btn small', text: 'Draw other noise words', data: { pk: 'redraw' }, onclick: () => { redraw(); S.draw('redraw'); } }));
        const p = C.noise(counts), raw = counts.map((c) => c / SENT.length);
        a.push(title('How noise words are drawn'), el('p', null, 'In proportion to how often a word occurs, but with the count raised to the power 0.75 first. That gives rare words a slightly better chance.'),
          el('table', { class: 'pp-sm' }, el('thead', null, el('tr', null, el('th', { text: 'word' }), el('th', { text: 'count' }), el('th', { text: 'share' }), el('th', null, 'with count', el('sup', { text: '0.75' })))),
            el('tbody', null, TYPES.map((word, j) => el('tr', null, el('th', { scope: 'row' }, T(word)), el('td', { text: String(counts[j]) }), el('td', { text: num(raw[j], 3) }), el('td', null, B(num(p[j], 3))))))));
      } else if (step === 2 || step === 3) {
        row = Math.min(row, others.length - 1);
        const loss = others.map((o, i) => -Math.log(o[2] ? sig[i] : 1 - sig[i]));
        eq.append(table({ corner: 'target', cols: step === 2 ? ['other word', 'c · w', 'σ(c · w)', 'should be'] : ['other word', 'σ(c · w)', 'its part of the loss'], rows: others.map(() => T(SENT[t])), rowOn: row,
          cell: (i, j) => {
            const o = others[i], cells = step === 2 ? [o[0], num(dots[i], 3), num(sig[i], 3), o[2] ? '1' : '0'] : [o[0], num(sig[i], 3), num(loss[i], 3)];
            const main = j === (step === 2 ? 2 : 2);
            return { text: cells[j], cls: (j === 0 || (step === 2 && j === 3) ? 'txt ' : '') + (i === row && main ? 'sel' : ''), key: 'r' + i + '_' + j, pick: () => { row = i; S.draw('r' + i + '_' + j); }, label: o[0] + ': ' + cells[j] };
          } }));
        const o = others[row];
        if (step === 2) {
          a.push(title('Is ', T(o[0]), ' a neighbour of ', T(SENT[t]), '?'),
            calc('c · w', vt(o[1]) + ' · ' + vt(w) + ' = ' + prod(o[1], w) + ' = ', B(num(dots[row], 3))),
            calc('σ', '1 ∕ (1 + e^' + fac(-dots[row], 3) + ') = 1 ∕ (1 + ' + num(Math.exp(-dots[row]), 3) + ') = ', B(num(sig[row], 3))),
            el('p', { class: 'muted', text: o[2] ? 'It is a real neighbour, so the model should say 1. It says ' + num(sig[row], 2) + '.' : 'It was drawn at random, so the model should say 0. It says ' + num(sig[row], 2) + '.' }));
          fig = plane();
          xl = App.excelBox('=1/(1+EXP(-(' + String(+dots[row].toFixed(3)) + ')))', '=1/(1+EKSP(-(' + String(+dots[row].toFixed(3)).replace('.', ',') + ')))');
        } else {
          a.push(title('The loss of this example'),
            others.map((x, i) => calc(x[0] + (x[2] ? ', true pair' : ', noise'), (x[2] ? '−ln(' + num(sig[i], 3) + ')' : '−ln(1 − ' + num(sig[i], 3) + ')') + ' = ', B(num(loss[i], 3)))),
            calc('sum', loss.map((x) => num(x, 3)).join(' + ') + ' = ', B(num(C.sum(loss), 3))),
            el('p', { class: 'muted', text: 'A perfect model would have a loss of 0. The largest part shows where it is most wrong.' }));
          xl = App.excelBox('=-LN(' + String(+sig[0].toFixed(3)) + ')', '=-LN(' + String(+sig[0].toFixed(3)).replace('.', ',') + ')');
        }
      } else {
        const u = C.sgnsStep(w, cp, cn, lr), before = C.sgnsLoss(w, cp, cn), after = C.sgnsLoss(u.w, u.cpos, u.cnegs);
        const rows = [[SENT[t] + ' as target, w', w, u.w]].concat(others.map((o, i) => [o[0] + ' as context' + (o[2] ? ', true' : ', noise'), o[1], i === 0 ? u.cpos : u.cnegs[i - 1]]));
        row = Math.min(row, rows.length - 1);
        eq.append(table({ cls: 'ct-wrap', corner: 'vector', cols: ['before', 'after one step'], rows: rows.map((r) => r[0]), rowOn: row,
          cell: (i, j) => ({ text: vt(rows[i][j + 1], 3), cls: 'wide ' + (i === row && j === 1 ? 'sel' : ''), key: 'u' + i + '_' + j, pick: () => { row = i; S.draw('u' + i + '_' + j); }, label: rows[i][0] + ' ' + (j ? 'after' : 'before') + ': ' + vt(rows[i][j + 1], 3) }) }),
          el('div', { class: 'pp-actions', style: { marginTop: '12px' } },
            el('div', { class: 'seg', role: 'group', 'aria-label': 'Learning rate' }, [0.1, 0.5, 1].map((v) => el('button', { type: 'button', 'aria-pressed': lr === v ? 'true' : 'false', data: { pk: 'lr' + v * 10 }, onclick: () => { lr = v; S.draw('lr' + v * 10); }, text: 'η = ' + v }))),
            el('button', { type: 'button', class: 'btn primary small', text: 'Take this step', data: { pk: 'take' }, onclick: () => { W[id(t)] = u.w; Cx[id(ci)] = u.cpos; negs.forEach((j, i) => { Cx[j] = u.cnegs[i]; }); done++; S.draw('take'); } }),
            el('span', { class: 'muted small', text: done ? 'Steps taken: ' + done : '' })));
        const g = row === 0 ? null : others[row - 1];
        a.push(title('Loss ' + num(before, 3) + ' → ' + num(after, 3)),
          row === 0 ? [el('p', null, 'The target moves towards its true neighbour and away from each noise word, each in proportion to how wrong the model was about it.'),
            calc('w', 'w − η·[(σ(c_pos·w) − 1)·c_pos + Σ σ(c_neg·w)·c_neg]'),
            calc(null, vt(w, 3) + ' − ' + lr + '·[' + fac(sig[0] - 1, 3) + '·' + vt(cp, 3) + cn.map((c, i) => ' + ' + num(sig[i + 1], 3) + '·' + vt(c, 3)).join('') + '] = ', B(vt(u.w, 3)))]
            : g[2] ? [el('p', null, 'The true neighbour moves towards the target. The more the model doubted the pair, the larger the step.'),
              calc('c_pos', 'c − η·(σ(c·w) − 1)·w = ' + vt(g[1], 3) + ' − ' + lr + '·' + fac(sig[0] - 1, 3) + '·' + vt(w, 3) + ' = ', B(vt(u.cpos, 3)))]
              : [el('p', null, 'A noise word moves away from the target. The more the model believed in the pair, the larger the step.'),
                calc('c_neg', 'c − η·σ(c·w)·w = ' + vt(g[1], 3) + ' − ' + lr + '·' + num(sig[row - 1], 3) + '·' + vt(w, 3) + ' = ', B(vt(u.cnegs[row - 2], 3)))]);
        fig = el('div', { class: 'pp-fig' }, App.plane([{ v: w, cls: 'q', dim: true }, { v: cp, cls: 'k', dim: true }].concat(cn.map((c) => ({ v: c, cls: 'k', dim: true })),
          [{ v: u.w, cls: 'q', label: SENT[t], strong: true }, { v: u.cpos, cls: 'k', label: SENT[ci] + ' ✓', strong: true }], u.cnegs.map((c, i) => ({ v: c, cls: 'k', label: TYPES[negs[i]] }))),
          { label: 'The vectors before and after the step.' }),
          el('p', { class: 'pp-cap' }, 'Faint: before the step. Solid: after it. ', T(SENT[t]), ' and ', T(SENT[ci]), ' have turned towards each other. Press “Take this step” a few times and watch the loss fall.'));
      }
      return { a, fig, xl };
    });
    S.draw();
    return null;
  });

  // ======================================================================
  // a small word2vec that trains in the page
  // ======================================================================
  const SHAPE = { name: 'circle', verb: 'square', drink: 'tri', animal: 'diamond' };
  function marker(kind, x, y, cls) {
    const r = 4.6;
    if (kind === 'circle') return sv('circle', { cx: x, cy: y, r, class: cls });
    if (kind === 'square') return sv('rect', { x: x - r + 0.4, y: y - r + 0.4, width: 2 * r - 0.8, height: 2 * r - 0.8, class: cls });
    if (kind === 'tri') return sv('path', { d: `M${x} ${y - r - 0.6}L${x + r + 0.4} ${y + r - 0.4}L${x - r - 0.4} ${y + r - 0.4}Z`, class: cls });
    return sv('path', { d: `M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z`, class: cls });
  }
  figure('fig-w2v', (root) => {
    const body = $('.fig-body', root);
    const V = C.TOY.vocab, ROUNDS = 400, PER = 200, N = 600;
    let seed = 1, r, corpus, cum, m, round = 0, playing = false, raf = 0, sel = 0, view = 0;
    const svgBox = el('div', { class: 'w2v-map' }), side = el('div', { class: 'w2v-side' }), bar = el('div', { class: 'pp-actions' });
    body.append(el('div', { class: 'pp-top' }, el('div', null, el('div', { class: 'fig-h', text: V.length + ' words, two numbers each' }),
      el('div', { class: 'w2v-legend' }, [['name', 'people'], ['verb', 'verbs'], ['drink', 'drinks'], ['animal', 'animals']].map(([g, t]) => el('span', null, (() => { const s = sv('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true' }); s.append(marker(SHAPE[g], 7, 7, 'pt')); return s; })(), t)))), bar),
      el('div', { class: 'w2v' }, svgBox, side));
    function reset(s) { seed = s; r = P.rng(seed); corpus = C.toyCorpus(N, r); cum = C.noiseCum(corpus, V.length); m = C.w2vInit(V.length, r); round = 0; view = 0; }
    const lrAt = (i) => 0.2 * (1 - 0.9 * i / ROUNDS);
    function train(k) { for (let i = 0; i < k && round < ROUNDS; i++, round++) C.w2vTrain(m, corpus, r, { L: 1, k: 2, lr: lrAt(round), count: PER, cum }); }
    function tick() { train(3); draw(); if (playing && round < ROUNDS) raf = requestAnimationFrame(tick); else { playing = false; draw(); } }
    function play() {
      if (playing) { playing = false; cancelAnimationFrame(raf); draw('play'); return; }
      if (round >= ROUNDS) reset(seed);
      if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) { train(ROUNDS); draw('play'); return; }
      playing = true; raf = requestAnimationFrame(tick); draw('play');
    }
    function draw(focusKey) {
      const Wd = 460, pad = 34;
      let ext = 0.6;
      for (const v of m.W) ext = Math.max(ext, Math.abs(v[0]), Math.abs(v[1]));
      view = Math.max(view * 0.97, ext * 1.12);                     // the frame follows the points without jumping
      const sc = (Wd / 2 - pad) / view, px = (v) => [Wd / 2 + v[0] * sc, Wd / 2 - v[1] * sc];
      const near = round ? C.nearest(m.W, sel).slice(0, 3) : [];
      const svg = sv('svg', { class: 'w2v-svg', viewBox: '0 0 ' + Wd + ' ' + Wd, role: 'group', 'aria-label': 'The words placed by their two numbers. Press a word to see its nearest neighbours.' });
      svg.append(sv('line', { class: 'ax', x1: 0, y1: Wd / 2, x2: Wd, y2: Wd / 2 }), sv('line', { class: 'ax', x1: Wd / 2, y1: 0, x2: Wd / 2, y2: Wd }));
      const spots = V.map((_, i) => px(m.W[i])), placed = [], labelAt = [];
      V.map((_, i) => i).sort((p, q) => spots[p][1] - spots[q][1]).forEach((i) => {
        const tw = V[i].length * 6.7 + 4, left = spots[i][0] + tw + 12 > Wd;
        const lx = left ? spots[i][0] - 9 - tw : spots[i][0] + 9;
        let ly = spots[i][1] + 4;
        while (placed.some((b) => lx < b[0] + b[2] && lx + tw > b[0] && Math.abs(ly - b[1]) < 11.5)) ly += 3;
        placed.push([lx, ly, tw]); labelAt[i] = [lx, ly];
      });
      const labels = [];
      V.forEach((word, i) => {
        const [x, y] = spots[i], state = i === sel ? ' sel' : near.some((n) => n[0] === i) ? ' near' : '';
        const g = sv('g', { class: 'w2v-pt' + state, tabindex: '0', role: 'button', 'aria-label': word + ', ' + C.TOY.group(word), data: { pk: 'w' + i } });
        g.append(sv('circle', { cx: x, cy: y, r: 11, class: 'hit' }), marker(SHAPE[C.TOY.group(word)], x, y, 'pt'));
        const pickIt = () => { sel = i; draw('w' + i); };
        g.addEventListener('click', pickIt);
        g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pickIt(); } });
        svg.append(g);
        // the labels go on top of all the points, so that a word can be pressed even where points coincide
        const label = sv('text', { class: 'w2v-lab' + state, x: labelAt[i][0].toFixed(1), y: labelAt[i][1].toFixed(1), data: { w: String(i) }, 'aria-hidden': 'true' }, word);
        label.addEventListener('click', pickIt);
        labels.push(label);
      });
      svg.append(...labels);
      clear(svgBox).append(svg);
      clear(bar).append(
        el('button', { type: 'button', class: 'btn primary small', data: { pk: 'play' }, onclick: play, text: playing ? 'Pause' : round >= ROUNDS ? 'Train again' : round ? 'Go on' : 'Train' }),
        el('button', { type: 'button', class: 'btn small', data: { pk: 'new' }, text: 'Other starting numbers', onclick: () => { playing = false; cancelAnimationFrame(raf); reset(Math.floor(Math.random() * 1e6) + 2); draw('new'); } }));
      clear(side).append(
        el('div', { class: 'w2v-stat' }, el('div', null, el('span', { class: 'muted', text: 'pairs seen' }), B(fmt.int(m.seen) + ' of ' + fmt.int(ROUNDS * PER))),
          el('div', null, el('span', { class: 'muted', text: 'loss, last ' + PER + ' pairs' }), B(round ? num(m.loss) : 'not started'))),
        el('div', { class: 'fig-h', text: 'Nearest to' }), el('div', { class: 'w2v-near' }, T(V[sel]),
          round ? near.map((n) => el('div', { class: 'w2v-nb' }, T(V[n[0]]), el('span', { class: 'num', text: 'cosine ' + num(n[1]) }))) : el('p', { class: 'muted', text: 'Nothing has been learned yet. The numbers are random.' })),
        el('p', { class: 'pp-cap' }, round >= ROUNDS ? 'Words that are used in the same way have ended up side by side: people with people, drinks with drinks. Nobody told the model which word is which kind. It only saw which words stand next to each other. In this toy language the words of one kind are used in exactly the same way, which is why they almost coincide.'
          : round ? 'The words are sorting themselves by the company they keep.' : 'Press “Train”. Each step takes a pair of neighbouring words from ' + N + ' three-word sentences of the toy language (“Kari likes milk”), draws two noise words, and makes the update of the worksheet above.'));
      if (focusKey) { const b = body.querySelector('[data-pk="' + focusKey + '"]'); if (b) b.focus({ preventScroll: true }); }
    }
    App.w2v = { finish() { playing = false; cancelAnimationFrame(raf); train(ROUNDS); draw(); }, reset(s) { reset(s); draw(); }, state: () => ({ round, seen: m.seen, loss: m.loss, W: m.W }) };
    reset(seed);
    draw();
    return null;
  });
})();
