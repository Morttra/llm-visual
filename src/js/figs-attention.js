/* ---------------------------------------------------------------------------
   Section 5, attention: the soft-lookup toy, one head step by step, the
   attention tables of all heads, and the test bench with knock-outs.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, tip, tipShow, tipHide, tipRows, vocab, stoi, S, set, figure, tok, vec, CFG } = App;
  const L = CFG.n_layer, H = CFG.n_head;
  const headName = (l, h) => (l + 1) + '.' + (h + 1);

  /* What each head does in THIS trained model. Measured with training/analyze.py
     (attention statistics over fresh stories, and knock-outs), not assumed. */
  const HEADS = App.HEADS = /*HEADS*/{
    '0.0': { job: 'Whose sentence is this?', text: 'Every word looks back at the name that began its sentence. A drink gets marked with its owner, and a verb learns who is acting. Layer 2 depends on both.' },
    '0.1': { job: 'A rough first look', text: 'From a verb it glances at earlier drinks or animals, whichever kind the verb calls for, without checking whose they are. With this head switched off, the model still gets about nine lookups in ten right.' },
    '1.0': { job: 'What has been said about this person?', text: 'From a name it looks at the verbs of earlier sentences about the same person. That is how the model knows that “likes” is used up once Kari’s drink has been stated.' },
    '1.1': { job: 'Look it up', text: 'From “orders” or “feeds” it finds the one drink or group of animals that is marked with the same person, and copies it over. When there is nothing to find, it rests on its own token.' },
  }/*END*/;
  const LOOKUP = App.LOOKUP = /*LOOKUP*/[1, 1]/*END*/;      // the head that copies the answer
  const OWNER = App.OWNER = /*OWNER*/[0, 0]/*END*/;         // the head that marks tokens with their sentence's name
  const HISTORY = App.HISTORY = /*HISTORY*/[1, 0]/*END*/;   // the head that checks what was said about a person
  S.layer = LOOKUP[0]; S.head = LOOKUP[1];

  // ------------------------------------------------ Figure 7: soft lookup
  figure('fig-lookup', (root) => {
    const body = $('.fig-body', root);
    const entries = [
      { label: 'Kari’s drink', k: [1, 1], v: 'milk' },
      { label: 'Ola’s drink', k: [-1, 1], v: 'juice' },
      { label: 'Kari’s animals', k: [1, -1], v: 'goats' },
      { label: 'Ola’s animals', k: [-1, -1], v: 'hens' },
    ];
    let q = [0.9, 0.8], beta = 2.5;
    const SZ = 320, C = SZ / 2, U = 78, LIM = 1.85;
    const plane = sv('svg', { class: 'lk-plane', viewBox: `0 0 ${SZ} ${SZ}`, width: SZ, height: SZ, role: 'group', 'aria-label': 'Query and keys drawn as arrows' });
    const defs = sv('defs');
    for (const [id, c] of [['ah-k', 'var(--k)'], ['ah-q', 'var(--q)']]) {
      defs.append(sv('marker', { id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' },
        sv('path', { d: 'M0 0L10 5L0 10z', fill: c })));
    }
    plane.append(defs,
      sv('line', { class: 'ax', x1: 8, x2: SZ - 8, y1: C, y2: C }), sv('line', { class: 'ax', x1: C, x2: C, y1: 8, y2: SZ - 8 }),
      sv('text', { class: 'axl', x: SZ - 8, y: C - 6, 'text-anchor': 'end', text: 'about Kari' }),
      sv('text', { class: 'axl', x: 8, y: C - 6, text: 'about Ola' }),
      sv('text', { class: 'axl', x: C + 6, y: 16, text: 'a drink' }),
      sv('text', { class: 'axl', x: C + 6, y: SZ - 8, text: 'animals' }));
    const P = (v) => [C + v[0] * U, C - v[1] * U];
    const keyLines = entries.map((e) => {
      const [x, y] = P(e.k);
      const ln = sv('line', { class: 'karrow', x1: C, y1: C, x2: x, y2: y, 'marker-end': 'url(#ah-k)' });
      const tx = sv('text', { class: 'klab', x: x + (e.k[0] > 0 ? 6 : -6), y: y + (e.k[1] > 0 ? -8 : 16), 'text-anchor': e.k[0] > 0 ? 'start' : 'end', text: e.label });
      plane.append(ln, tx);
      return ln;
    });
    const qLine = sv('line', { class: 'qarrow', x1: C, y1: C, 'marker-end': 'url(#ah-q)' });
    const qHandle = sv('circle', { class: 'qhandle', r: 13, tabindex: 0, role: 'slider', 'aria-label': 'Query vector. Drag, or use the arrow keys.', 'aria-valuetext': '' });
    const qLab = sv('text', { class: 'qlab', text: 'query' });
    plane.append(qLine, qLab, qHandle);

    const table = el('div', { class: 'lk-table' });
    const result = el('div', { class: 'lk-result' });
    const qRead = el('span', { class: 'num' });
    const slider = el('input', { type: 'range', id: 'lk-beta', min: 0, max: 8, step: 0.1, value: beta });
    const sOut = el('output', { for: 'lk-beta' });
    slider.addEventListener('input', () => { beta = +slider.value; draw(); });
    const presets = [['Kari’s drink', [0.9, 0.9]], ['Ola’s animals', [-0.9, -0.9]], ['Anything of Kari’s', [1.2, 0]], ['Any drink', [0, 1.2]], ['Nothing at all', [0, 0]]];
    const pRow = el('div', { class: 'btn-row' }, el('span', { class: 'muted', text: 'Ask for:' }),
      presets.map(([t, v]) => el('button', { class: 'btn small', type: 'button', text: t, onclick: () => { q = v.slice(); draw(); } })));

    body.append(el('div', { class: 'lk' },
      el('div', { class: 'lk-left' }, plane,
        el('div', { class: 'ctl', style: { marginTop: '10px' } }, el('label', { for: 'lk-beta' }, 'Sharpness (scores are multiplied by this)', sOut), slider)),
      el('div', { class: 'lk-right' }, pRow,
        el('div', { class: 'fig-h' }, 'The query is ', qRead),
        table,
        el('div', { class: 'fig-h', text: 'What comes back: every value, in proportion to its weight' }), result)));

    function draw() {
      const [x, y] = P(q);
      const len = Math.hypot(q[0], q[1]);
      qLine.setAttribute('x2', len < 0.05 ? C : x - (q[0] / len) * 12);
      qLine.setAttribute('y2', len < 0.05 ? C : y + (q[1] / len) * 12);
      qLine.style.display = len < 0.2 ? 'none' : '';
      qHandle.setAttribute('cx', x); qHandle.setAttribute('cy', y);
      qLab.setAttribute('x', x + (q[0] > 0.9 ? -16 : 16)); qLab.setAttribute('y', y + (q[1] > 0 ? 24 : -14)); qLab.setAttribute('text-anchor', q[0] > 0.9 ? 'end' : 'start');
      qRead.textContent = '(' + fmt.num(q[0], 1) + ', ' + fmt.num(q[1], 1) + ')';
      qHandle.setAttribute('aria-valuetext', 'query ' + q[0].toFixed(1) + ', ' + q[1].toFixed(1));
      sOut.textContent = '× ' + beta.toFixed(1);
      const scores = entries.map((e) => q[0] * e.k[0] + q[1] * e.k[1]);
      const w = TModel.softmax(Float64Array.from(scores.map((s) => s * beta)));
      clear(table).append(
        el('div', { class: 'lk-h' }, el('span', null, el('span', { class: 'rk', text: 'key' })), el('span', { text: 'score = query · key' }), el('span', { text: 'weight' }), el('span', null, el('span', { class: 'rv', text: 'value' }))));
      entries.forEach((e, i) => {
        const s = scores[i];
        keyLines[i].style.opacity = 0.35 + 0.65 * w[i];
        keyLines[i].style.strokeWidth = 1.5 + 3 * w[i];
        table.append(el('div', { class: 'lk-row' },
          el('span', { class: 'lk-key' }, e.label, el('small', { class: 'mono', text: ' (' + e.k[0] + ', ' + e.k[1] + ')' })),
          el('span', { class: 'lk-score' },
            el('span', { class: 'dbar' }, el('u'), el('i', { style: s >= 0 ? { left: '50%', width: (s / 3.8 * 50) + '%' } : { left: (50 + s / 3.8 * 50) + '%', width: (-s / 3.8 * 50) + '%' } })),
            el('span', { class: 'num', text: fmt.signed(s, 2) })),
          el('span', { class: 'lk-w' }, el('span', { class: 'meter' }, el('i', { style: { width: (w[i] * 100) + '%' } })), el('span', { class: 'num', text: fmt.pct(w[i]) })),
          el('span', null, el('span', { class: 'tok val', text: e.v }))));
      });
      clear(result);
      const bar = el('div', { class: 'segbar', role: 'img', 'aria-label': 'Result: ' + entries.map((e, i) => fmt.pct(w[i]) + ' ' + e.v).join(', ') });
      entries.forEach((e, i) => {
        if (w[i] < 0.004) return;
        const seg = el('div', { class: 'seg-part', style: { flexGrow: w[i], flexBasis: 0 }, tabindex: 0 }, w[i] > 0.13 ? el('span', { text: e.v + ' ' + fmt.pct(w[i]) }) : null);
        tip(seg, () => tipRows(fmt.pct(w[i]), e.v));
        bar.append(seg);
      });
      const top = w.indexOf(Math.max(...w));
      result.append(bar, el('p', { class: 'muted', style: { margin: '8px 0 0' } },
        w[top] > 0.9 ? 'Almost a normal lookup: the answer is practically “' + entries[top].v + '”.'
          : w[top] < 0.3 ? 'No key stands out, so the result is close to the average of everything.'
            : 'A blend. The query does not single out one entry.'));
    }
    // dragging and keys
    const toQ = (e) => {
      const r = plane.getBoundingClientRect();
      const vx = ((e.clientX - r.left) / r.width * SZ - C) / U, vy = -((e.clientY - r.top) / r.height * SZ - C) / U;
      q = [Math.max(-LIM, Math.min(LIM, vx)), Math.max(-LIM, Math.min(LIM, vy))];
      draw();
    };
    let dragging = false;
    plane.addEventListener('pointerdown', (e) => { dragging = true; plane.setPointerCapture(e.pointerId); toQ(e); e.preventDefault(); });
    plane.addEventListener('pointermove', (e) => { if (dragging) toQ(e); });
    const end = () => { dragging = false; };
    plane.addEventListener('pointerup', end); plane.addEventListener('pointercancel', end);
    qHandle.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
      if (!d) return;
      e.preventDefault();
      q = [Math.max(-LIM, Math.min(LIM, q[0] + d[0])), Math.max(-LIM, Math.min(LIM, q[1] + d[1]))];
      draw();
    });
    draw();
    return null;
  });

  // ------------------------------------------- Figure 8: one head, one reader
  const STEPS = [
    ['Make a query', (c) => ['The reading token turns its own vector ', el('i', { text: 'x' }), ' into a query: ', el('span', { class: 'rq', html: 'q = W<sub>Q</sub>·x' }), '. W', el('sub', { text: 'Q' }), ' is a table of learned numbers that belongs to this head. Read the query as the question this token asks.']],
    ['Every token offers a key', () => ['Every token, the reader included, turns its vector into a key in the same way: ', el('span', { class: 'rk', html: 'k = W<sub>K</sub>·x' }), '. A key says what this token can be found by.']],
    ['Compare the query with each key', (c) => ['Multiply the query and a key number by number, add up, and divide by √' + c.dh + ' ≈ ' + Math.sqrt(c.dh).toFixed(1) + ': ', el('b', { text: 'score = q · k ∕ √d' }), '. A high score means “this is what I was looking for”. Pick a row to see its sum worked out below.']],
    ['Hide the future', (c) => [c.later ? c.later + (c.later === 1 ? ' token comes' : ' tokens come') + ' after the reader. Their scores are set to −∞, so they will get a weight of exactly 0.'
      : 'Tokens after the reader would get a score of −∞ and a weight of 0. This reader is the last token, so nothing is hidden. Pick an earlier reader to see the mask at work.']],
    ['Turn scores into weights', () => ['Softmax: ', el('b', { text: 'weight = e^score ∕ (sum of e^score over all rows)' }), '. The weights are positive and add up to 100%. These weights are what people mean by “the attention pattern”.']],
    ['Collect the values', () => ['Every token also offers a value, ', el('span', { class: 'rv', html: 'v = W<sub>V</sub>·x' }), ': what it hands over when it is read. The reader takes all the values at once, each scaled by its weight, and adds them up.']],
    ['Write the result into the stream', (c) => ['The mix goes through one more learned table, W', el('sub', { text: 'O' }), ', which turns it back into ' + c.D + ' numbers, and is ', el('b', { text: 'added' }), ' to the reader’s own vector: ', el('b', { html: 'x ← x + W<sub>O</sub>·mix' }), '. The reader now carries a piece of what it read.']],
  ];

  figure('fig-head', (root) => {
    const body = $('.fig-body', root);
    let step = 0;             // 0 = show everything
    let cmp = null;           // the source row whose dot product is worked out
    let showAll = false;
    const readerRow = el('div', { class: 'tokrow' });
    const headRow = el('div', { class: 'seg', role: 'group', 'aria-label': 'Attention head' });
    const stepRow = el('div', { class: 'steps', role: 'group', 'aria-label': 'Step' });
    const explain = el('div', { class: 'hd-explain', 'aria-live': 'polite' });
    const stage = el('div', { class: 'hd-stage scroll-x' });
    const verdict = el('p', { class: 'hd-verdict' });
    const cmpBox = el('div', { class: 'hd-cmp' });
    body.append(
      el('div', { class: 'hd-top' },
        el('div', null, el('div', { class: 'fig-h', text: 'The token that reads' }), el('div', { style: { height: '6px' } }), readerRow),
        el('div', null, el('div', { class: 'fig-h', text: 'Head' }), el('div', { style: { height: '6px' } }), headRow)),
      el('div', { class: 'hd-steps' }, stepRow), explain,
      el('div', { class: 'hd-main' }, el('div', { class: 'hd-left' }, stage, verdict), cmpBox));

    return (ctx) => {
      const { tr, pos, words, model, T } = ctx;
      const l = ctx.S.layer, h = ctx.S.head, ly = tr.layers[l], dh = model.dh;
      // controls
      clear(readerRow);
      words.forEach((w, i) => readerRow.append(tok(w, { button: true, fk: 'hdr' + i, cls: i === pos ? 'reader' : '', onclick: () => { cmp = null; set({ pos: i }); } })));
      clear(headRow);
      for (let a = 0; a < L; a++) for (let b = 0; b < H; b++) {
        headRow.append(el('button', { type: 'button', 'aria-pressed': a === l && b === h ? 'true' : 'false', data: { fk: 'hdh' + a + b },
          text: headName(a, b) + ' ' + HEADS[a + '.' + b].job, onclick: () => { cmp = null; set({ layer: a, head: b }); } }));
      }
      clear(stepRow);
      const mk = (i, label) => el('button', { type: 'button', class: 'step' + (step === i ? ' on' : ''), 'aria-pressed': step === i ? 'true' : 'false', data: { fk: 'hds' + i },
        onclick: () => { step = i; set({}); } }, i ? el('b', { text: i }) : null, label);
      stepRow.append(mk(0, 'All steps'));
      STEPS.forEach((s, i) => stepRow.append(mk(i + 1, s[0])));
      const later = T - 1 - pos;
      clear(explain);
      if (step) explain.append(el('b', { text: step + '. ' + STEPS[step - 1][0] + '. ' }), ...STEPS[step - 1][1]({ dh, D: model.D, later }));
      else explain.append('Head ', el('b', { text: headName(l, h) }), ' in layer ' + (l + 1) + ', with ', el('span', { class: 'tok reader', text: words[pos] }), ' as the reader. Press a step to walk through it.');

      // numbers
      const q = ly.q[h][pos], att = ly.att[h][pos], sc = ly.scores[h][pos];
      const kmax = App.robustMax([q], ly.k[h].slice(0, pos + 1));
      const vmax = App.robustMax(ly.v[h].slice(0, pos + 1), [ly.z[h][pos]]);
      let best = 0; for (let j = 1; j <= pos; j++) if (att[j] > att[best]) best = j;
      if (cmp == null || cmp > pos) cmp = best;
      let smax = 1e-9; for (let j = 0; j <= pos; j++) smax = Math.max(smax, Math.abs(sc[j]));
      // which rows to show
      let rows = [];
      for (let j = 0; j <= pos; j++) rows.push(j);
      let hiddenLow = 0, hiddenMass = 0;
      if (rows.length > 12 && !showAll) {
        const keep = new Set(rows.slice().sort((a, b) => att[b] - att[a]).slice(0, 8));
        keep.add(pos); keep.add(cmp);
        for (const j of rows) if (!keep.has(j)) { hiddenLow++; hiddenMass += att[j]; }
        rows = rows.filter((j) => keep.has(j));
      }
      const dim = (cols) => (step && !cols.includes(step) ? ' dim' : '');
      const bw = 4, strip = { bw, gap: 1, h: 24 };
      const g = el('div', { class: 'hd-grid' });
      // the query sits above the key column
      g.append(el('div', { class: 'hd-q' + dim([1, 3]) },
        el('span', { class: 'hd-lab' }, el('span', { class: 'rq', text: 'query' })),
        vec(q, { ...strip, cls: 'q', max: kmax, name: 'query' }),
        el('span', { class: 'hd-lab' }, 'the question ', el('span', { class: 'mono', text: words[pos] }), ' asks in this head')));
      g.append(el('div', { class: 'hd-hrow' },
        el('span', { text: 'token' }),
        el('span', { class: dim([2, 3]) }, el('span', { class: 'rk', text: 'key' })),
        el('span', { class: dim([3, 4, 5]), text: 'score' }),
        el('span', { class: dim([5, 6]), text: 'weight' }),
        el('span', { class: dim([6]) }, el('span', { class: 'rv', text: 'value' }))));
      for (const j of rows) {
        const s = sc[j];
        const row = el('button', { type: 'button', class: 'hd-row' + (j === cmp ? ' cmp' : '') + (j === pos ? ' self' : ''), data: { fk: 'hdrow' + j },
          'aria-label': 'Work out the score for ' + words[j] + ', token ' + (j + 1), onclick: () => { cmp = j; set({}); } },
          el('span', { class: 'hd-tok' }, tok(words[j]), j === pos ? el('small', { text: 'itself' }) : null),
          el('span', { class: 'hd-vec' + dim([2, 3]) }, vec(ly.k[h][j], { ...strip, cls: 'k', max: kmax, name: 'key of ' + words[j] })),
          el('span', { class: 'hd-num' + dim([3, 4, 5]) },
            el('span', { class: 'dbar' }, el('u'), el('i', { style: s >= 0 ? { left: '50%', width: (s / smax * 50) + '%' } : { left: (50 + s / smax * 50) + '%', width: (-s / smax * 50) + '%' } })),
            el('span', { class: 'num', text: fmt.signed(s, 1) })),
          el('span', { class: 'hd-num' + dim([5, 6]) }, el('span', { class: 'meter' }, el('i', { style: { width: (att[j] * 100) + '%' } })), el('span', { class: 'num', text: fmt.pct(att[j]) })),
          el('span', { class: 'hd-vec' + dim([6]) }, vec(ly.v[h][j], { ...strip, cls: 'v', max: vmax, name: 'value of ' + words[j] })));
        g.append(row);
      }
      if (hiddenLow) {
        g.append(el('div', { class: 'hd-note' }, hiddenLow + ' more tokens with small weights, ' + fmt.pct(hiddenMass) + ' together. ',
          el('button', { class: 'btn small', type: 'button', text: 'Show all rows', onclick: () => { showAll = true; set({}); } })));
      } else if (showAll && pos + 1 > 12) {
        g.append(el('div', { class: 'hd-note' }, el('button', { class: 'btn small', type: 'button', text: 'Show fewer rows', onclick: () => { showAll = false; set({}); } })));
      }
      if (later) g.append(el('div', { class: 'hd-note mask' + dim([4]) }, later + (later === 1 ? ' later token' : ' later tokens') + ' (',
        el('span', { class: 'mono', text: words.slice(pos + 1, pos + 4).join(' ') + (later > 3 ? ' …' : '') }), '): hidden from the reader, score −∞, weight 0'));
      // the result
      g.append(el('div', { class: 'hd-out' + dim([6, 7]) },
        el('span', { class: 'hd-lab' }, 'the mix: Σ weight × ', el('span', { class: 'rv', text: 'value' })),
        vec(ly.z[h][pos], { ...strip, cls: 'v', max: vmax, name: 'weighted mix of values' })));
      const off = ctx.S.off.has('h' + l + '.' + h);
      const wrote = el('div', { class: 'hd-out' + dim([7]) },
        el('span', { class: 'hd-lab' }, 'added to the stream of ', el('span', { class: 'mono', text: words[pos] }), off ? ' (switched off: thrown away)' : ''),
        vec(ly.headOut[h][pos], { bw: 3, gap: 1, h: 24, cls: 'x', max: App.robustMax(ly.headOut.map((x) => x[pos])), name: 'what this head adds to the stream' }));
      g.append(wrote);
      // what would the reader predict without this head? (a second run of the model with the head switched off)
      if (!off) {
        const alt = TModel.forward(model, ctx.S.ids, App.ablation(l + '.' + h)).probs[pos];
        const now = tr.probs[pos];
        const arg = (p) => { let m = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[m]) m = i; return m; };
        const a = arg(now), b = arg(alt);
        const changed = a !== b || Math.abs(now[a] - alt[a]) > 0.05;
        clear(verdict).append(el('b', { text: 'Does this lookup matter? ' }), 'With this head, ', el('span', { class: 'mono', text: words[pos] }), ' predicts ', tok(a), ' ',
          el('b', { class: 'num', text: fmt.pct(now[a]) }), '. With the head switched off: ', tok(b), ' ', el('b', { class: 'num', text: fmt.pct(alt[b]) }), changed ? '.' : '. No real difference for this token.');
      } else clear(verdict).append(el('b', { text: 'This head is switched off. ' }), 'Its result is computed but not added to the stream.');
      clear(stage).append(g);

      // the dot product, worked out for one row
      const k = ly.k[h][cmp];
      const prod = Float64Array.from(q, (x, i) => x * k[i]);
      let sum = 0; for (const p of prod) sum += p;
      const big = { bw: 6, gap: 2, h: 34 };
      clear(cmpBox).append(
        el('div', { class: 'fig-h' }, 'The score for ', el('span', { class: 'mono', text: words[cmp] }), ', worked out'),
        el('div', { class: 'cmp-grid' + (step && ![2, 3].includes(step) && step !== 1 ? ' dim' : '') },
          el('span', { class: 'cmp-l' }, el('span', { class: 'rq', text: 'query' })), vec(q, { ...big, cls: 'q', max: kmax, name: 'query' }),
          el('span', { class: 'cmp-l' }, '× ', el('span', { class: 'rk', text: 'key' })), vec(k, { ...big, cls: 'k', max: kmax, name: 'key of ' + words[cmp] }),
          el('span', { class: 'cmp-l', text: '= products' }), vec(prod, { ...big, cls: 'x', name: 'query × key, number by number' }),
          el('span', { class: 'cmp-l', text: 'added up' }), el('span', { class: 'num cmp-sum' }, el('b', { text: fmt.signed(sum, 1) }), ' ∕ √' + dh + ' = ', el('b', { text: fmt.signed(sum / Math.sqrt(dh), 1) }))),
        el('p', { class: 'muted cmp-note', text: 'Where the two shapes rise and fall together, the products point up and the score grows. Where they disagree, the products point down.' }));
    };
  });

  // -------------------------------------- Figure 9: attention tables of all heads
  function matrix(ctx, l, h, opts) {
    const { tr, T, pos, words } = ctx;
    const att = tr.layers[l].att[h];
    const cs = opts.cell, lab = opts.labels ? opts.labW : 0, top = opts.labels ? opts.labH : 0;
    const W = lab + T * cs + (opts.labels ? 30 : 1), Ht = top + T * cs + 1;
    const svg = sv('svg', { class: 'mx' + (opts.labels ? ' big' : ''), width: W, height: Ht, viewBox: `0 0 ${W} ${Ht}`, role: 'img',
      'aria-label': 'Attention weights of head ' + headName(l, h) });
    svg.append(sv('rect', { class: 'mx-bg', x: lab, y: top, width: T * cs, height: T * cs }));
    // the hidden future
    svg.append(sv('path', { class: 'mx-mask', d: `M${lab + cs} ${top}L${lab + T * cs} ${top}L${lab + T * cs} ${top + (T - 1) * cs}Z` }));
    let d = '';
    for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) {
      const a = att[i][j];
      if (a < 0.012) continue;
      svg.append(sv('rect', { class: 'mx-c', x: lab + j * cs + 0.5, y: top + i * cs + 0.5, width: cs - 1, height: cs - 1, 'fill-opacity': Math.min(1, a).toFixed(3) }));
    }
    if (opts.labels) {
      for (let i = 0; i < T; i++) {
        svg.append(sv('text', { class: 'mx-l' + (i === pos ? ' sel' : ''), x: lab - 6, y: top + i * cs + cs / 2 + 4, 'text-anchor': 'end', text: words[i] }));
        svg.append(sv('text', { class: 'mx-l', x: lab + i * cs + cs / 2 + 4, y: top - 6, transform: `rotate(-55 ${lab + i * cs + cs / 2 + 4} ${top - 6})`, text: words[i] }));
      }
      if (T >= 6) svg.append(sv('text', { class: 'mx-hid', x: lab + T * cs - 8, y: top + cs * 1.1 + 4, 'text-anchor': 'end', text: 'the future: hidden' }));
      svg.append(sv('rect', { class: 'mx-row', x: lab, y: top + pos * cs, width: T * cs, height: cs }));
      // one transparent strip per row for picking, one hover read-out for cells
      const over = sv('rect', { x: lab, y: top, width: T * cs, height: T * cs, fill: 'transparent', style: { cursor: 'pointer' } });
      const at = (e) => {
        const r = svg.getBoundingClientRect();
        const i = Math.floor(((e.clientY - r.top) / r.height * Ht - top) / cs), j = Math.floor(((e.clientX - r.left) / r.width * W - lab) / cs);
        return [Math.max(0, Math.min(T - 1, i)), Math.max(0, Math.min(T - 1, j))];
      };
      over.addEventListener('pointermove', (e) => {
        const [i, j] = at(e);
        tipShow(over, j > i ? tipRows('hidden', '“' + words[i] + '” may not read “' + words[j] + '”: it comes later') : tipRows(fmt.pct(att[i][j]), '“' + words[i] + '” reads “' + words[j] + '”' + (i === j ? ' (itself)' : '')), e);
      });
      over.addEventListener('pointerleave', tipHide);
      over.addEventListener('click', (e) => set({ pos: at(e)[0] }));
      svg.append(over);
    } else {
      svg.append(sv('rect', { class: 'mx-row', x: 0, y: pos * cs, width: T * cs, height: cs }));
    }
    return svg;
  }
  App.matrix = matrix;

  figure('fig-matrix', (root) => {
    const body = $('.fig-body', root);
    const big = el('div', { class: 'mxb scroll-x' });
    const side = el('div', { class: 'mx-side' });
    const title = el('div', { class: 'fig-h' });
    const cap = el('p', { class: 'muted', style: { margin: '6px 0 0' } });
    body.append(el('div', { class: 'mxw' }, el('div', { class: 'mx-main' }, title, big, cap), side));
    return (ctx) => {
      const { T, pos, words } = ctx, l = ctx.S.layer, h = ctx.S.head;
      title.textContent = 'Head ' + headName(l, h) + ': ' + HEADS[l + '.' + h].job;
      const cell = Math.max(13, Math.min(30, Math.floor(430 / T)));
      clear(big).append(matrix(ctx, l, h, { cell, labels: true, labW: 58, labH: 56 }));
      const row = ctx.tr.layers[l].att[h][pos];
      let best = 0; for (let j = 1; j <= pos; j++) if (row[j] > row[best]) best = j;
      clear(cap).append('Marked row: ', el('span', { class: 'mono', text: words[pos] }), ' reads mostly ', el('span', { class: 'mono', text: words[best] }),
        best === pos ? ' (itself)' : '', ', ' + fmt.pct(row[best]) + '.');
      clear(side);
      for (let a = 0; a < L; a++) for (let b = 0; b < H; b++) {
        const on = a === l && b === h, off = ctx.S.off.has('h' + a + '.' + b);
        const mini = Math.max(4, Math.min(11, Math.floor(118 / T)));
        side.append(el('button', { type: 'button', class: 'mx-card' + (on ? ' on' : '') + (off ? ' off' : ''), 'aria-pressed': on ? 'true' : 'false', data: { fk: 'mxc' + a + b },
          onclick: () => set({ layer: a, head: b }) },
          matrix(ctx, a, b, { cell: mini }),
          el('span', { class: 'mx-cap' }, el('b', { text: headName(a, b) }), ' ' + HEADS[a + '.' + b].job, off ? el('em', { text: ' (off)' }) : null)));
      }
    };
  });

  // the list of head jobs in the running text
  figure('head-jobs', (root) => {
    for (let a = 0; a < L; a++) for (let b = 0; b < H; b++) {
      const k = a + '.' + b;
      root.append(el('div', { class: 'job' },
        el('button', { class: 'btn small', type: 'button', text: 'Head ' + headName(a, b), 'aria-label': 'Show head ' + headName(a, b) + ' in the figures',
          onclick: () => { set({ layer: a, head: b }); document.getElementById('fig-matrix').scrollIntoView({ block: 'center' }); } }),
        el('div', null, el('b', { text: HEADS[k].job }), el('br'), HEADS[k].text)));
    }
    return null;
  });

  // ------------------------------------------------ Figure 10: test bench
  const MAIN = '<s> Kari likes milk . Ola likes juice . Kari orders';
  const EXPERIMENTS = App.EXPERIMENTS = [
    { name: 'Everything switched on', prompt: MAIN, off: [],
      say: 'The starting point. The answer is in the story, and the model finds it.' },
    { name: 'Change the fact', prompt: '<s> Kari likes cocoa . Ola likes juice . Kari orders', off: [],
      say: 'One word of the story is different, and the answer follows it. The model is reading, not remembering.' },
    { name: 'Ask about the other person', prompt: '<s> Kari likes milk . Ola likes juice . Ola orders', off: [],
      say: 'Same story, another name in the last sentence. The lookup lands on the other drink.' },
    { name: 'Ask for the animals', prompt: '<s> Kari likes milk . Kari keeps goats . Ola likes juice . Kari feeds', off: [],
      say: 'Kari now has a drink and animals in the story. The verb “feeds” makes the query ask for the right kind of thing.' },
    { name: 'Take the fact away', prompt: '<s> Ola likes juice . Kari orders', off: [],
      say: 'Nothing in the story says what Kari drinks. The model does not grab Ola’s juice. It falls back on Kari’s habit from the stories it was trained on: tea, close to the true 80%.' },
    { name: 'Switch off the lookup head', prompt: MAIN, off: ['h' + LOOKUP.join('.')],
      say: 'The fact is in the story, but the head that fetches it is off. The model answers as if the story said nothing: tea, Kari’s habit. This one head is the model’s ability to read a fact out of the text.' },
    { name: 'Erase the mark on “milk”', prompt: MAIN, off: [], offAt: { [OWNER.join('.')]: [3] },
      say: 'Head ' + headName(OWNER[0], OWNER[1]) + ' is switched off for one single token, “milk”. Everything else runs as usual. “milk” no longer carries the mark that says whose drink it is, so the lookup head cannot match it, and the model answers with the other drink in the story. This is the two layers working together, shown by breaking the link between them.' },
    { name: 'Switch off “whose sentence?”', prompt: '<s> Kari likes milk . Ola likes juice . Ola orders', off: ['h' + OWNER.join('.')],
      say: 'The question is about Ola, so the answer should be juice. With head ' + headName(OWNER[0], OWNER[1]) + ' off everywhere, no drink is marked with an owner and the last token does not know who is ordering. The model still takes a drink from the story, but it cannot tell which one is meant.' },
    { name: 'Switch off “what has been said?”', prompt: '<s> Kari likes milk . Ola likes juice . Kari', off: ['h' + HISTORY.join('.')],
      say: 'A different question: which verb follows “Kari”? The story has already said what Kari likes, so “likes” should be out. With this head off, the model has lost track of that, and “likes” is back among its guesses.' },
  ];

  figure('fig-bench', (root) => {
    const body = $('.fig-body', root);
    const list = el('div', { class: 'bn-list', role: 'group', 'aria-label': 'Experiments' });
    const say = el('p', { class: 'bn-say', 'aria-live': 'polite' });
    const prompt = el('div', { class: 'tokrow' });
    const parts = el('div', { class: 'bn-parts' });
    const bars = el('div', { class: 'bn-bars' });
    const whyEl = el('p', { class: 'muted', style: { margin: '10px 0 0' } });
    let current = 0;
    EXPERIMENTS.forEach((x, i) => list.append(el('button', { type: 'button', class: 'bn-x', data: { fk: 'bnx' + i },
      onclick: () => { current = i; App.set({ ids: App.ids(x.prompt), pos: null, off: new Set(x.off), offAt: x.offAt || {}, ckpt: App.LAST }); } },
      el('b', { text: i + 1 }), x.name)));
    body.append(el('div', { class: 'bn' },
      el('div', null, el('div', { class: 'fig-h', text: 'Experiments' }), el('div', { style: { height: '8px' } }), list),
      el('div', { class: 'bn-right' }, say,
        el('div', { class: 'fig-h', text: 'Prompt (press a word to change it)' }), el('div', { style: { height: '8px' } }), prompt,
        el('div', { class: 'fig-h', text: 'Parts (press to switch off or on)' }), el('div', { style: { height: '8px' } }), parts,
        el('div', { class: 'fig-h', text: 'The model’s answer' }), el('div', { style: { height: '8px' } }), bars, whyEl)));
    return (ctx) => {
      const text = ctx.words.join(' ');
      const offKey = Array.from(ctx.S.off).sort().join(',') + '|' + JSON.stringify(ctx.S.offAt);
      const match = EXPERIMENTS.findIndex((x) => x.prompt === text && x.off.slice().sort().join(',') + '|' + JSON.stringify(x.offAt || {}) === offKey);
      Array.from(list.children).forEach((b, i) => { b.classList.toggle('on', i === match); b.setAttribute('aria-pressed', i === match ? 'true' : 'false'); });
      clear(say);
      if (match >= 0) say.append(el('b', { text: EXPERIMENTS[match].name + '. ' }), EXPERIMENTS[match].say);
      else say.append(el('b', { text: 'Your own experiment. ' }), 'Compare the bars with the tick marks: the ticks show what a model that had learned the rules perfectly would say.');
      clear(prompt).append(...App.promptRow(ctx, 'bnp'));
      clear(parts);
      const toggle = (key, label) => {
        const off = ctx.S.off.has(key);
        return el('button', { type: 'button', class: 'part' + (off ? ' off' : ''), 'aria-pressed': off ? 'true' : 'false', data: { fk: 'bnpart' + key },
          'aria-label': label + (off ? ', switched off' : ', switched on'),
          onclick: () => { const n = new Set(ctx.S.off); if (off) n.delete(key); else n.add(key); set({ off: n, offAt: {} }); } },
          el('span', { class: 'part-s', text: off ? 'off' : 'on' }), label);
      };
      for (let a = 0; a < L; a++) {
        const g = el('div', { class: 'part-g' }, el('span', { class: 'muted', text: 'Layer ' + (a + 1) }));
        for (let b = 0; b < H; b++) g.append(toggle('h' + a + '.' + b, 'Head ' + headName(a, b) + ': ' + HEADS[a + '.' + b].job));
        g.append(toggle('m' + a, 'MLP ' + (a + 1)));
        parts.append(g);
      }
      for (const k in ctx.S.offAt) {
        const [a, b] = k.split('.').map(Number);
        parts.append(el('div', { class: 'part-note' }, 'Head ' + headName(a, b) + ' is off for ' + ctx.S.offAt[k].map((i) => '“' + ctx.words[i] + '” (token ' + (i + 1) + ')').join(', ') + ' only.'));
      }
      // answer: the six likeliest tokens, plus any the rules call for
      const p = ctx.next, r = ctx.rules;
      const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
      const show = new Set(order.filter((id, r) => r < 3 || (r < 6 && p[id] >= 0.01)));
      if (r.ok && r.kind !== 'done') for (const w in r.dist) if (r.dist[w] >= 0.15) show.add(stoi[w]);
      clear(bars);
      for (const id of order) {
        if (!show.has(id)) continue;
        const truth = r.ok && r.kind !== 'done' ? (r.dist[vocab[id]] || 0) : null;
        bars.append(el('div', { class: 'bn-row' }, tok(id),
          el('span', { class: 'meter tall' }, el('i', { style: { width: (p[id] * 100) + '%' } }), truth ? el('u', { style: { left: 'min(' + (truth * 100) + '%, 100% - 2px)' } }) : null),
          el('span', { class: 'num', text: fmt.pct(p[id]) })));
      }
      const w = App.why(ctx);
      clear(whyEl).append(...w.nodes);
    };
  });
})();
