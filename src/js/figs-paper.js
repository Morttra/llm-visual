/* ---------------------------------------------------------------------------
   Section 6, attention on paper: one head with three tokens and two numbers
   per vector. Every table of the matrix form is on screen, every result can
   be opened to see the sum behind it, and the numbers can be changed.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, figure, tok } = App;
  const P = Paper;

  const whole = (x) => Math.abs(x - Math.round(x)) < 1e-9;
  /** A number the way you would write it on paper: whole numbers plain, the rest with d decimals. */
  const num = (x, d = 2) => (x === -Infinity ? '−∞' : whole(x) ? fmt.num(Math.round(x), 0) : fmt.num(x, d));
  const fac = (x, d) => (x < 0 ? '(' + num(x, d) + ')' : num(x, d));       // a negative factor goes in brackets
  const vecText = (v, d) => '(' + v.map((x) => num(x, d)).join(', ') + ')';
  const sub = (s) => el('sub', { text: s });
  const ROLE = { Q: 'q', K: 'k', V: 'v' };
  const NAMES = { Q: 'query', K: 'key', V: 'value' };
  const role = (p) => el('span', { class: 'r' + ROLE[p], text: p });
  const wName = (p) => el('span', { class: 'pm-w' }, 'W', sub(p));
  const no = (t) => el('i', { class: 'pp-no', lang: 'no', text: t });

  const STEPS = [
    ['Project', () => ['Every token is one row of X. Multiplying X by three learned tables gives three new tables with a row for each token: ', role('Q'), ' = X·W', sub('Q'), ' holds the queries, ', role('K'), ' = X·W', sub('K'),
      ' the keys and ', role('V'), ' = X·W', sub('V'), ' the values. In Norwegian: ', no('lærte projeksjoner'), '. The three W tables are what training has learned. Every number further down is worked out from them, new for each text.']],
    ['Scores', () => ['Every query meets every key. The number in row ', el('i', { text: 'i' }), ', column ', el('i', { text: 'j' }), ' of ', role('Q'), '·', role('K'), el('sup', { text: 'T' }),
      ' is the dot product (', no('skalarprodukt'), ') of token ', el('i', { text: 'i' }), '’s query and token ', el('i', { text: 'j' }), '’s key. K', el('sup', { text: 'T' }), ' is K laid on its side, so that each key is a column.']],
    ['Scale', (c) => ['Every score is divided by √d', sub('k'), '. Here d', sub('k'), ' is the length of a query or key vector: ' + c.dk + ' numbers, so the divisor is √' + c.dk + ' ≈ ' + Math.sqrt(c.dk).toFixed(3) + '.']],
    ['Mask', () => ['The causal mask (', no('kausalmaske'), ') M is added: 0 where a token may read, which is itself and everything before it, and −∞ for every token after it. A score of −∞ cannot survive the next step, so the future is shut out.']],
    ['Softmax per row', () => ['Row by row (', no('radvis'), '): take e to the power of each score and divide by the total of the row. e to the power of −∞ is 0, so masked tokens get a weight of exactly 0. Every row now adds up to 1. This table is the attention matrix, A.']],
    ['Weighted sum', () => ['Each row of A·', role('V'), ' is one token’s output: every value vector it may read, multiplied by its weight, all added up (', no('vektet sum'),
      '). This is what the head delivers for that token, before it is joined to the other heads’ outputs.']],
  ];

  /* The textbook formula, with the part each step computes. */
  function formulaLine(step) {
    const part = (steps, ...kids) => el('span', { class: 'pf' + (steps.includes(step) ? ' on' : '') }, kids);
    return [part([5], 'Z = '), part([4], 'softmax('), ' ', part([0, 1], role('Q')), part([1], '·'), part([0, 1], role('K'), el('sup', { text: 'T' })), ' ', part([2], '∕ √d', sub('k')), ' ',
      part([3], '+ M'), ' ', part([4], ')'), ' ', part([5], '·'), ' ', part([0, 5], role('V'))];
  }

  /**
   * A matrix as a real table with brackets. o: {name, shape, cls, rows: [labels] | null, cols: [labels] | null, rowOn, colOn,
   * cell(i, j) -> {text, cls, style, key, label, pick} or {input: {value, label, set}}}
   */
  function mat(nr, nc, o) {
    const t = el('table', { class: 'pm-t' });
    if (o.cols) {
      const hr = el('tr', null, o.rows ? el('td', { class: 'pm-corner' }) : null);
      for (let j = 0; j < nc; j++) hr.append(el('th', { scope: 'col', class: 'pm-cl' + (o.colOn === j ? ' on' : '') }, o.cols[j]));
      t.append(el('thead', null, hr));
    }
    const tb = el('tbody');
    for (let i = 0; i < nr; i++) {
      const tr = el('tr', { class: (i === 0 ? 'first ' : '') + (i === nr - 1 ? 'last ' : '') + (o.rowOn === i ? 'on' : '') });
      if (o.rows) tr.append(el('th', { scope: 'row', class: 'pm-rl' }, el('span', { class: 'tok' + (o.rowOn === i ? ' reader' : ''), text: o.rows[i] })));
      for (let j = 0; j < nc; j++) {
        const c = o.cell(i, j);
        const td = el('td', { class: 'pm-c' + (j === 0 ? ' c0' : '') + (j === nc - 1 ? ' c1' : '') + (c.cls ? ' ' + c.cls : ''), style: c.style });
        if (c.input) {
          const inp = el('input', { type: 'number', class: 'pm-in', step: '1', min: '-9', max: '9', value: String(c.input.value), 'aria-label': c.input.label });
          inp.addEventListener('input', () => { const v = parseFloat(inp.value.replace(',', '.')); if (Number.isFinite(v)) c.input.set(Math.max(-99, Math.min(99, v))); });
          inp.addEventListener('change', () => { if (!Number.isFinite(parseFloat(inp.value))) { inp.value = '0'; c.input.set(0); } });
          td.append(inp);
        } else if (c.pick) td.append(el('button', { type: 'button', class: 'pm-b', 'aria-label': c.label, data: { pk: c.key }, onclick: c.pick, text: c.text }));
        else td.append(el('span', { class: 'pm-s', text: c.text }));
        tr.append(td);
      }
      tb.append(tr);
    }
    t.append(tb);
    return el('div', { class: 'pm' + (o.cols ? '' : ' nocols') + (o.wide ? ' wide' : '') + (o.cls ? ' ' + o.cls : '') },
      el('div', { class: 'pm-name' }, el('span', { class: 'pm-nm' }, o.name), o.shape ? el('span', { class: 'pm-shape', text: o.shape }) : null), t);
  }
  App.mat = mat;       // other sections draw their tables, planes and Excel boxes with the same components
  const op = (...kids) => el('div', { class: 'pp-op' }, kids);
  const decimals = (M) => M.some((r) => r.some((x) => Number.isFinite(x) && !whole(x)));

  /** Vectors drawn as arrows (or dots) on a flat page. items: [{v, cls, label, dot, dim, strong}] */
  function plane(items, o = {}) {
    const W = 240;
    let x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    for (const it of items) { x0 = Math.min(x0, it.v[0]); x1 = Math.max(x1, it.v[0]); y0 = Math.min(y0, it.v[1]); y1 = Math.max(y1, it.v[1]); }
    const span = Math.max(x1 - x0, y1 - y0, 2) + 1.5, mx = (x0 + x1) / 2, my = (y0 + y1) / 2, s = W / span;
    const px = (v) => [W / 2 + (v[0] - mx) * s, W / 2 - (v[1] - my) * s];
    const [c, cy] = px([0, 0]);
    const svg = sv('svg', { class: 'pp-plane', viewBox: '0 0 ' + W + ' ' + W, width: W, height: W, role: 'img', 'aria-label': o.label || '' });
    for (let g = Math.ceil(mx - span / 2); g <= Math.floor(mx + span / 2); g++) {
      const gx = px([g, 0])[0];
      if (g) svg.append(sv('line', { class: 'grid', x1: gx, y1: 0, x2: gx, y2: W }), sv('text', { class: 'tick', x: gx, y: cy + 12, 'text-anchor': 'middle' }, num(g)));
    }
    for (let g = Math.ceil(my - span / 2); g <= Math.floor(my + span / 2); g++) {
      const gy = px([0, g])[1];
      if (g) svg.append(sv('line', { class: 'grid', x1: 0, y1: gy, x2: W, y2: gy }), sv('text', { class: 'tick', x: c - 5, y: gy + 3.5, 'text-anchor': 'end' }, num(g)));
    }
    svg.append(sv('line', { class: 'ax', x1: 0, y1: cy, x2: W, y2: cy }), sv('line', { class: 'ax', x1: c, y1: 0, x2: c, y2: W }));
    if (o.hull && o.hull.length > 1) svg.append(sv(o.hull.length > 2 ? 'polygon' : 'polyline', { class: 'hull', points: o.hull.map((v) => px(v).join(',')).join(' ') }));
    const marks = items.map((it) => px(it.v));
    const taken = marks.map(([x, y]) => [x - 7, y - 7, x + 7, y + 7]);
    const mid = o.hull && o.hull.length ? px([o.hull.reduce((t, v) => t + v[0], 0) / o.hull.length, o.hull.reduce((t, v) => t + v[1], 0) / o.hull.length]) : [c, cy];
    const labels = [];
    items.forEach((it, n) => {
      const [x, y] = marks[n];
      const g = sv('g', { class: 'vec ' + it.cls + (it.dim ? ' dim' : '') + (it.strong ? ' strong' : '') });
      const len = Math.hypot(x - c, y - cy);
      if (it.dot) g.append(sv('circle', { cx: x, cy: y, r: it.strong ? 6 : 5 }));
      else if (len < 1) g.append(sv('circle', { cx: c, cy, r: 3.5 }));
      else {
        const ux = (x - c) / len, uy = (y - cy) / len, hx = x - ux * 10, hy = y - uy * 10;
        g.append(sv('line', { x1: c, y1: cy, x2: hx, y2: hy }),
          sv('polygon', { points: [[x, y], [hx - uy * 4.6, hy + ux * 4.6], [hx + uy * 4.6, hy - ux * 4.6]].map((p) => p.map((v) => v.toFixed(1)).join(',')).join(' ') }));
      }
      svg.append(g);
      if (!it.label) return;
      const ref = it.dot ? mid : [c, cy];
      const dx = x - ref[0], dy = y - ref[1], tw = it.label.length * 6.4 + 4;
      const side = (right) => (right ? ['start', x + 10, y + 4] : ['end', x - 10, y + 4]);
      const vert = (up) => ['middle', x, up ? y - 11 : y + 19];
      let cands = [side(dx >= 0), vert(dy <= 0), vert(dy > 0), side(dx < 0)];
      if (Math.abs(dy) > Math.abs(dx)) cands = [cands[1], cands[0], cands[3], cands[2]];
      const box = ([anchor, lx, ly]) => { const x0 = anchor === 'start' ? lx : anchor === 'end' ? lx - tw : lx - tw / 2; return [x0, ly - 10, x0 + tw, ly + 3]; };
      const free = (b) => b[0] >= 1 && b[2] <= W - 1 && b[1] >= 1 && b[3] <= W - 1 && !taken.some((t, k) => k !== n && b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1]);
      const best = cands.find((cand) => free(box(cand))) || cands[0];
      taken.push(box(best));
      labels.push(sv('text', { class: 'lab ' + it.cls, x: best[1].toFixed(1), y: best[2].toFixed(1), 'text-anchor': best[0] }, it.label));
    });
    svg.append(...labels);
    return svg;
  }

  /** The "In Excel" box. en / no are HTML strings; ranges are written in italics. */
  const excel = (en, nb, note) => el('div', { class: 'pp-xl' },
    el('div', { class: 'pp-xl-h', text: 'In Excel' }),
    el('div', { class: 'pp-xl-row' }, el('span', { text: 'English' }), el('code', { html: en })),
    el('div', { class: 'pp-xl-row' }, el('span', { text: 'Norwegian' }), el('code', { html: nb })),
    note ? el('p', { class: 'pp-xl-note' }, note) : null);

  App.plane = plane;
  App.excelBox = excel;

  figure('fig-paper', (root) => {
    const body = $('.fig-body', root);
    const fresh = () => JSON.parse(JSON.stringify(P.DEFAULT));
    let sheet = fresh();
    const toks = sheet.tokens, N = toks.length;
    let step = 0, reader = N - 1, col = 0, comp = 0, proj = 'Q', cover = false;
    const shown = new Set();

    const readerRow = el('div', { class: 'tokrow' });
    const stepRow = el('div', { class: 'steps', role: 'group', 'aria-label': 'Step of the calculation' });
    const formula = el('p', { class: 'pp-formula' });
    const explain = el('div', { class: 'hd-explain', 'aria-live': 'polite' });
    const eq = el('div', { class: 'pp-eq scroll-x' });
    const work = el('div', { class: 'pp-work', 'aria-live': 'polite' });
    const main = el('div', { class: 'pp-main' }, eq, work);
    const coverBox = el('input', { type: 'checkbox', id: 'pp-cover' });
    coverBox.addEventListener('change', () => { cover = coverBox.checked; shown.clear(); draw(); });
    body.append(
      el('div', { class: 'pp-top' },
        el('div', null, el('div', { class: 'fig-h', text: 'The token that reads' }), el('div', { style: { height: '6px' } }), readerRow),
        el('div', { class: 'pp-actions' },
          el('label', { class: 'pp-check', for: 'pp-cover' }, coverBox, 'Cover the results'),
          el('button', { type: 'button', class: 'btn small', text: 'New numbers', onclick: () => { sheet = P.randomSheet(Math.random); shown.clear(); draw(); } }),
          el('button', { type: 'button', class: 'btn small', text: 'First example', onclick: () => { sheet = fresh(); shown.clear(); draw(); } }))),
      el('div', { class: 'hd-steps' }, stepRow), formula, explain,
      main);

    // -- what is revealed while the results are covered
    const key = (id, i, j) => step + id + i + '.' + j;
    const group = (id, i, j) => (step === 0 || step >= 4 ? Array.from({ length: id === 'A' ? N : 2 }, (_, c) => key(id, i, c)) : [key(id, i, j)]);
    const hid = (id, i, j) => cover && !shown.has(key(id, i, j));
    const targetId = () => ['', 'S', 'C', 'D', 'A', 'Z'][step] || proj;
    const targetShown = () => !cover || shown.has(key(targetId(), reader, step === 0 || step >= 4 ? 0 : col));

    function choose(id, i, j) {
      for (const k of group(id, i, j)) shown.add(k);
      reader = i;
      if (step === 0) proj = id;
      else if (step === 5) comp = j;
      else col = j;
      draw(id + i + '.' + j);
    }

    /** A table whose cells can be pressed: the results of the current step. */
    function result(id, name, M, o = {}) {
      const square = M[0].length === N;
      return mat(M.length, M[0].length, Object.assign({
        name, shape: M.length + ' × ' + M[0].length, rows: toks, rowOn: reader, cols: square ? toks : null, colOn: square && step < 4 ? col : -1, cls: o.role || '', wide: decimals(M),
        cell: (i, j) => {
          const cov = hid(id, i, j);
          const sel = i === reader && (step === 0 ? id === proj : step === 5 ? true : step === 4 ? true : j === col);
          const strong = sel && (step === 5 ? j === comp : step === 4 ? j === col : true);
          const extra = !cov && o.cellx ? o.cellx(i, j) : {};
          return { text: cov ? '?' : num(M[i][j]), key: id + i + '.' + j, pick: () => choose(id, i, j),
            label: (o.say || name) + ', row ' + toks[i] + (square ? ', column ' + toks[j] : ', number ' + (j + 1)) + (cov ? ': covered, press to show' : ': ' + num(M[i][j])),
            cls: (cov ? 'hid ' : '') + (sel ? 'sel ' : '') + (strong ? 'strong ' : '') + (extra.cls || ''), style: extra.style };
        },
      }, o.mat || {}));
    }
    /** A table that is only shown: the inputs of the current step. */
    const given = (name, M, o = {}) => mat(M.length, M[0].length, Object.assign({
      name, shape: M.length + ' × ' + M[0].length, rows: toks, rowOn: reader, cols: M[0].length === N ? toks : null, colOn: M[0].length === N && step < 4 ? col : -1, cls: o.role || '', wide: decimals(M),
      cell: (i, j) => Object.assign({ text: num(M[i][j]) }, o.cellx ? o.cellx(i, j) : {}),
    }, o.mat || {}));
    const heat = (A) => (i, j) => (A[i][j] > 0.004 ? { style: { backgroundColor: 'color-mix(in srgb, var(--ink) ' + Math.round(A[i][j] * 82) + '%, transparent)', color: A[i][j] > 0.52 ? 'var(--surface)' : null } } : { cls: 'zero' });

    let fillEq = () => {};
    function draw(focusKey) {
      if (step === 5 && comp > 1) comp = 0;
      clear(readerRow);
      toks.forEach((w, i) => readerRow.append(tok(w, { button: true, cls: i === reader ? 'reader' : '', onclick: () => { reader = i; draw(); }, label: w + ', make this the token that reads' })));
      clear(stepRow);
      STEPS.forEach((s, i) => stepRow.append(el('button', { type: 'button', class: 'step' + (step === i ? ' on' : ''), 'aria-pressed': step === i ? 'true' : 'false', data: { pk: 'step' + i },
        onclick: () => { step = i; draw('step' + i); } }, el('b', { text: i + 1 }), s[0])));
      clear(formula).append(...formulaLine(step));
      formula.setAttribute('aria-label', 'Z equals softmax of Q times K transposed, divided by the square root of d k, plus M, times V. Step ' + (step + 1) + ' is highlighted.');
      clear(explain).append(el('b', { text: (step + 1) + '. ' + STEPS[step][0] + '. ' }), ...STEPS[step][1]({ dk: sheet.WQ[0].length }));

      clear(eq);
      main.className = 'pp-main ' + (step === 0 ? 'side' : 'stack');
      if (step === 0) {
        const hold = { Q: el('div'), K: el('div'), V: el('div') };
        const input = (name, k, rows) => mat(sheet[k].length, 2, { name, shape: sheet[k].length + ' × 2', rows, rowOn: rows ? reader : -1,
          cell: (i, j) => ({ input: { value: sheet[k][i][j], label: k + ', row ' + (rows ? rows[i] : i + 1) + ', number ' + (j + 1), set: (v) => { sheet[k][i][j] = v; shown.clear(); fill(); } } }) });
        eq.append(el('div', { class: 'pp-eq1' }, input('X', 'X', toks),
          el('div', { class: 'pp-fan' }, ['Q', 'K', 'V'].map((p) => el('div', { class: 'pp-term' + (p === proj ? ' on' : '') }, op('·'), input(wName(p), 'W' + p, null), op('='), hold[p])))));
        fillEq = (h) => {
          for (const p of ['Q', 'K', 'V']) clear(hold[p]).append(result(p, role(p), h[p], { role: ROLE[p], say: p }));
        };
      } else {
        fillEq = (h) => {
          clear(eq);
          const dk = h.dk, row = el('div', { class: 'pp-row' });
          if (step === 1) {
            const KT = P.transpose(h.K);
            row.append(given(role('Q'), h.Q, { role: 'q', cellx: (i) => ({ cls: i === reader ? 'qrow' : '' }) }), op('·'),
              mat(2, N, { name: [role('K'), el('sup', { text: 'T' })], shape: '2 × ' + N, cls: 'k', cols: toks, colOn: col, cell: (i, j) => ({ text: num(KT[i][j]), cls: j === col ? 'kcol' : '' }) }), op('='),
              result('S', ['Q·K', el('sup', { text: 'T' })], h.S, { say: 'Score' }));
          } else if (step === 2) {
            row.append(given(['Q·K', el('sup', { text: 'T' })], h.S, { cellx: (i, j) => ({ cls: i === reader && j === col ? 'sel' : '' }) }), op('∕ √' + dk), op('='), result('C', 'scaled scores', h.Sc, { say: 'Scaled score' }));
          } else if (step === 3) {
            row.append(given('scaled scores', h.Sc, { cellx: (i, j) => ({ cls: i === reader && j === col ? 'sel' : '' }) }), op('+'),
              given('M', h.M, { cellx: (i, j) => ({ cls: (h.M[i][j] ? 'inf ' : 'zero ') + (i === reader && j === col ? 'sel' : '') }) }), op('='),
              result('D', 'masked scores', h.Sm, { say: 'Masked score', cellx: (i, j) => ({ cls: j > i ? 'neg' : '' }) }));
          } else if (step === 4) {
            row.append(given('masked scores', h.Sm, { cellx: (i, j) => ({ cls: j > i ? 'neg' : '' }) }), op(el('span', null, 'softmax'), el('small', null, 'row by row'), el('span', { class: 'pp-arrow', 'aria-hidden': 'true', text: '→' })),
              result('A', 'A', h.A, { say: 'Attention weight', cellx: heat(h.A) }));
          } else {
            const a = h.A[reader];
            row.append(given('A', h.A, { cellx: heat(h.A) }), op('·'),
              given(role('V'), h.V, { role: 'v', mat: { rowOn: -1 }, cellx: (i) => ({ style: a[i] > 0.004 ? { backgroundColor: 'color-mix(in srgb, var(--v) ' + Math.round(12 + a[i] * 55) + '%, transparent)' } : null, cls: a[i] > 0.004 ? '' : 'zero' }) }), op('='),
              result('Z', 'Z', h.Z, { say: 'Output' }));
          }
          eq.append(row);
        };
      }
      fill();
      if (focusKey) { const b = body.querySelector('[data-pk="' + focusKey + '"]'); if (b) b.focus({ preventScroll: true }); }
    }

    function fill() {
      const h = P.head(sheet.X, sheet.WQ, sheet.WK, sheet.WV);
      fillEq(h);
      const w = working(h);
      work.className = 'pp-work' + (w.fig ? ' has-fig' : '');
      clear(work).append(...[el('div', { class: 'pp-work-a' }, w.a), w.fig, w.xl].filter(Boolean));
    }

    // ------------------------------------------------ the sum behind a number
    const calc = (label, ...kids) => el('p', { class: 'pp-calc' }, label ? el('span', { class: 'pp-calc-l', text: label }) : null, el('span', null, kids));
    const T = (i) => el('span', { class: 'tok', text: toks[i] });
    const products = (a, b, d) => a.map((x, k) => fac(x, d) + '·' + fac(b[k])).join(' + ');

    function working(h) {
      const i = reader, dk = h.dk, out = [];
      let fig = null, xl = null;
      const title = (...kids) => el('div', { class: 'pp-work-h' }, kids);
      if (!targetShown()) {
        out.push(title('Your turn'), el('p', { class: 'muted', text: 'Work out a number of this step on paper or in Excel, then press its cell to check it.' }));
      } else if (step === 0) {
        const p = proj, W = sheet['W' + p], x = sheet.X[i], r = h[p][i];
        out.push(title('The ', NAMES[p], ' of ', T(i)),
          el('p', null, 'Row of X for ', T(i), ' times W', sub(p), ': go along the row and down a column, multiply pair by pair, add up.'),
          calc('1st number', products(x, [W[0][0], W[1][0]]) + ' = ', el('b', { text: num(r[0]) })),
          calc('2nd number', products(x, [W[0][1], W[1][1]]) + ' = ', el('b', { text: num(r[1]) })));
        fig = el('div', { class: 'pp-fig' }, plane([{ v: x, cls: 'x', label: 'x' }, { v: h.Q[i], cls: 'q', label: 'q', strong: p === 'Q' }, { v: h.K[i], cls: 'k', label: 'k', strong: p === 'K' }, { v: h.V[i], cls: 'v', label: 'v', strong: p === 'V' }],
            { label: 'The vector of ' + toks[i] + ' and its query, key and value, drawn as arrows.' }),
            el('p', { class: 'pp-cap' }, 'One token, three views of it. Each table turns and stretches the same ', el('b', { text: 'x' }), ' in its own way.'));
      } else if (step === 1) {
        const j = col;
        out.push(title('Query of ', T(i), ' with key of ', T(j)),
          el('p', null, 'Multiply number by number and add up.'),
          calc(vecText(h.Q[i]) + ' · ' + vecText(h.K[j]), products(h.Q[i], h.K[j]) + ' = ', el('b', { text: num(h.S[i][j]) })));
        fig = el('div', { class: 'pp-fig' }, plane([{ v: h.Q[i], cls: 'q', label: 'query', strong: true }].concat(h.K.map((k, n) => ({ v: k, cls: 'k', label: toks[n] + ' ' + num(h.S[i][n]), strong: n === j, dim: n !== j }))),
            { label: 'The query of ' + toks[i] + ' and the three keys as arrows, each key with its score.' }),
            el('p', { class: 'pp-cap' }, 'Blue: the query of ', T(i), '. Orange: the keys, each with its score. A key that points the same way as the query scores high; one at a right angle scores 0.'));
      } else if (step === 2) {
        const j = col;
        out.push(title('Score of ', T(i), ' reading ', T(j)),
          calc(null, num(h.S[i][j]) + ' ∕ √' + dk + ' = ' + num(h.S[i][j]) + ' ∕ ' + Math.sqrt(dk).toFixed(3) + ' = ', el('b', { text: num(h.Sc[i][j]) })),
          el('p', { class: 'muted' }, 'With vectors of 2 numbers this changes little. With the 24 of the model on this page, or the 64 of GPT-2, it keeps the scores from growing with the length of the vectors.'));
      } else if (step === 3) {
        const j = col, later = j > i;
        out.push(title(T(i), ' reading ', T(j)),
          later ? el('p', null, T(j), ' comes after ', T(i), '. The mask adds −∞, so the score becomes −∞ whatever it was: ', T(i), ' cannot read ', T(j), '.')
            : el('p', null, i === j ? 'A token may read itself.' : [T(j), ' comes before ', T(i), '.'], ' The mask adds 0, and the score stays ', el('b', { text: num(h.Sc[i][j]) }), '.'),
          calc(null, num(h.Sc[i][j]) + ' + ' + fac(h.M[i][j]) + ' = ', el('b', { text: num(h.Sm[i][j]) })));
      } else if (step === 4) {
        const e = h.Sm[i].map((s) => (s === -Infinity ? 0 : Math.exp(s))), tot = e.reduce((a, b) => a + b, 0);
        const tb = el('table', { class: 'pp-sm' }, el('thead', null, el('tr', null, el('th', { text: 'token' }), el('th', { text: 'score' }), el('th', null, 'e', el('sup', { text: 'score' })), el('th', { text: 'weight' }))));
        const bodyRows = el('tbody');
        h.Sm[i].forEach((s, j) => bodyRows.append(el('tr', { class: (j === col ? 'on ' : '') + (s === -Infinity ? 'off' : '') }, el('th', { scope: 'row' }, T(j)), el('td', { text: num(s) }), el('td', { text: num(e[j]) }),
          el('td', null, el('b', { text: num(h.A[i][j], 3) })))));
        bodyRows.append(el('tr', { class: 'tot' }, el('th', { scope: 'row', text: 'sum' }), el('td'), el('td', { text: num(tot) }), el('td', { text: num(h.A[i].reduce((a, b) => a + b, 0)) })));
        tb.append(bodyRows);
        const j = h.Sm[i][col] === -Infinity ? i : col;
        out.push(title('The row of ', T(i)), tb,
          calc('weight on ' + toks[j], num(e[j]) + ' ∕ ' + num(tot) + ' = ', el('b', { text: num(h.A[i][j], 3) })),
          el('p', { class: 'muted' }, i === 0 ? 'The first token can read only itself, so its weight is 1 whatever its score.' : 'Worked with the scores before rounding, so your last digit can differ by one.'));
      } else {
        const a = h.A[i], av = [];
        for (let j = 0; j <= i; j++) av.push(j);
        const terms = av.map((j) => num(a[j], 3) + '·' + vecText(h.V[j])).join(' + ');
        const line = (c) => av.map((j) => num(a[j], 3) + '·' + fac(h.V[j][c])).join(' + ');
        out.push(title('The output for ', T(i)),
          calc('z', terms),
          calc('1st number', line(0) + ' = ', el('b', { text: num(h.Z[i][0]) })),
          calc('2nd number', line(1) + ' = ', el('b', { text: num(h.Z[i][1]) })));
        fig = el('div', { class: 'pp-fig' }, plane(h.V.map((v, j) => ({ v, cls: 'v', dot: true, dim: j > i, label: toks[j] + (j <= i ? ' ' + num(a[j]) : '') })).concat([{ v: h.Z[i], cls: 'z', dot: true, strong: true, label: 'z' }]),
            { hull: av.map((j) => h.V[j]), label: 'The value vectors as points and the output z among them.' }),
            el('p', { class: 'pp-cap' }, 'Green: the values, each with its weight. The dot marked z: the output. The weights are positive and add up to 1, so the output always lies ',
              i === 0 ? 'on the only value it can read.' : i === 1 ? 'on the line between the two values it can read, nearest the heavier one.' : 'inside the triangle of the values, nearest the heaviest one.'));
      }
      // how to do this step in Excel
      if (step === 0) xl = (excel('=MMULT(<i>X</i>, <i>W<sub>' + proj + '</sub></i>)', '=MMULT(<i>X</i>; <i>W<sub>' + proj + '</sub></i>)', 'Gives the whole table at once. In older versions, select the output cells first and finish with Ctrl+Shift+Enter.'));
      else if (step === 1) xl = (excel('=SUMPRODUCT(<i>query</i>, <i>key</i>)', '=SUMMERPRODUKT(<i>query</i>; <i>key</i>)', ['One score. The whole table: ', el('code', { html: '=MMULT(<i>Q</i>, TRANSPOSE(<i>K</i>))' }), ', in Norwegian ', el('code', { html: '=MMULT(<i>Q</i>; TRANSPONER(<i>K</i>))' }), '.']));
      else if (step === 2) xl = (excel('=<i>score</i>/SQRT(' + dk + ')', '=<i>score</i>/ROT(' + dk + ')'));
      else if (step === 3) xl = (el('div', { class: 'pp-xl' }, el('div', { class: 'pp-xl-h', text: 'In Excel' }), el('p', { class: 'pp-xl-note', text: 'Nothing to work out. Leave the masked cells out of the next step and give them the weight 0.' })));
      else if (step === 4) xl = (excel('=EXP(<i>score</i>)', '=EKSP(<i>score</i>)', ['One cell for each token the row may read. Then each weight is ', el('code', { html: '=<i>cell</i>/SUM(<i>those cells</i>)' }), ', in Norwegian ', el('code', { html: '=<i>cell</i>/SUMMER(<i>those cells</i>)' }), '.']));
      else xl = (excel('=MMULT(<i>row of weights</i>, <i>V</i>)', '=MMULT(<i>row of weights</i>; <i>V</i>)', 'Gives both numbers of the output. The working above uses the weights before rounding; with weights rounded to two decimals, as an exam task gives them, the last digit can differ.'));
      if (!targetShown()) fig = null;
      return { a: out, fig, xl };
    }

    draw();
    return null;
  });
})();
