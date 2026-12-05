/* ---------------------------------------------------------------------------
   Section 15, exam practice: draws the tasks that quiz.js describes, takes the
   answers, marks them and shows the working. One task at a time.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, figure } = App;
  const Q = Quiz, { f, n, vt } = Quiz.fmt;

  const KIND = {
    num: ['Calculation', 'regneoppgave', 'Fill in the number. A comma or a full stop both work as the decimal sign.'],
    single: ['One right answer', 'flervalg', 'Choose one.'],
    multi: ['Several right answers', 'flersvar', 'Each right tick earns a point and each wrong tick takes one away, so tick only what you are sure of.'],
    order: ['Put in order', 'rekkefølge', 'Move the steps until the first is at the top.'],
    match: ['Pair up', 'kobling', 'Choose a description for each item.'],
  };
  const SECTION = { paper: 'Attention on paper', attention: 'Attention', machine: 'The machine in one picture', readout: 'From vector back to token', vectors: 'Tokens become vectors',
    stream: 'The stream that carries everything', mlp: 'The MLP', training: 'Where the numbers come from', rag: 'Why putting text in the prompt works',
    bert: 'BERT', classic: 'Before the transformer', ngram: 'n-grams', tfidf: 'tf-idf', skipgram: 'Skip-gram', word2vec: 'word2vec' };
  const html = (s, tag = 'span', cls) => el(tag, { html: s, class: cls });
  const pts = (x) => n(Math.round(x * 100) / 100);

  // ------------------------------------------------ pieces a task is made of
  function matrix(bk) {
    const M = bk.mat, heat = bk.heat;
    return el('div', { class: 'qz-mat scroll-x' }, App.mat(M.length, M[0].length, {
      name: html(bk.name || ''), rows: bk.rows || null, cols: bk.cols || null, rowOn: -1, colOn: -1, wide: heat || M.flat().some((x) => !Number.isInteger(x)),
      cell: (i, j) => {
        const x = M[i][j];
        if (!heat) return { text: n(x) };
        if (x === 0) return { text: '0', cls: 'zero' };
        return { text: f(x), style: x > 0 ? { backgroundColor: 'color-mix(in srgb, var(--ink) ' + Math.round(Math.min(1, x) * 82) + '%, transparent)', color: x > 0.52 ? 'var(--surface)' : null } : null };
      },
    }));
  }
  function bars(list) {
    const max = Math.max(...list.map((x) => x[1]));
    return el('div', { class: 'qz-bars', role: 'img', 'aria-label': 'Bar chart: ' + list.map(([w, p]) => w + ' ' + f(p)).join(', ') },
      list.map(([w, p]) => el('div', { class: 'qz-bar' }, el('span', { class: 'tok', text: w }), el('span', { class: 'qz-bar-t' }, el('i', { style: { width: (p / max * 100).toFixed(1) + '%' } })), el('span', { class: 'num', text: f(p) }))));
  }
  /** One transformer block for one position, with the parts lettered instead of named. */
  function blockDiagram() {
    const s = sv('svg', { class: 'qz-block', viewBox: '0 0 400 330', width: 400, height: 330, role: 'img',
      'aria-label': 'Diagram of one transformer block for one token. A vertical line carries the token’s vector upwards. Twice, a branch leaves the line, passes a box marked norm and then a larger box, and returns to the line at a plus sign. The lower large box, A, also receives arrows from the vectors of the tokens before. The upper large box, B, receives nothing else. C marks the vertical line where it runs past box A.' });
    const line = (pts, cls) => sv('polyline', { class: cls || 'ln', points: pts.map((p) => p.join(',')).join(' ') });
    const head = (x, y, dir) => sv('polygon', { class: 'ah', points: (dir === 'up' ? [[x, y], [x - 5, y + 9], [x + 5, y + 9]] : dir === 'left' ? [[x, y], [x + 9, y - 5], [x + 9, y + 5]] : [[x, y], [x - 9, y - 5], [x - 9, y + 5]]).map((p) => p.join(',')).join(' ') });
    const box = (x, y, w, h, label, cls) => [sv('rect', { class: 'bx ' + (cls || ''), x, y, width: w, height: h, rx: 7 }), label ? sv('text', { class: cls === 'big' ? 'lt' : 'sm', x: x + w / 2, y: y + h / 2 + (cls === 'big' ? 6 : 4), 'text-anchor': 'middle' }, label) : null];
    const plus = (x, y) => [sv('circle', { class: 'pl', cx: x, cy: y, r: 11 }), sv('text', { class: 'plt', x, y: y + 5, 'text-anchor': 'middle' }, '+')];
    const X = 110, BX = 215, MX = BX + 45;
    // the stream
    s.append(line([[X, 314], [X, 22]], 'ln stream'), head(X, 12, 'up'), sv('text', { class: 'sm', x: X, y: 327, 'text-anchor': 'middle' }, 'one token’s vector'));
    // lower branch: off the stream, norm, A, back to the stream at a plus
    s.append(line([[X, 294], [MX, 294], [MX, 278]]), head(MX, 270, 'up'), ...box(BX + 15, 248, 60, 22, 'norm'), line([[MX, 248], [MX, 236]]), head(MX, 228, 'up'),
      ...box(BX, 190, 90, 38, 'A', 'big'), line([[BX, 209], [X + 21, 209]]), head(X + 12, 209, 'left'), ...plus(X, 209));
    // other positions feed A
    s.append(line([[392, 202], [BX + 100, 202]], 'ln other'), head(BX + 91, 202, 'left'), line([[392, 216], [BX + 100, 216]], 'ln other'), head(BX + 91, 216, 'left'),
      sv('text', { class: 'sm', x: 392, y: 178, 'text-anchor': 'end' }, 'vectors of the'), sv('text', { class: 'sm', x: 392, y: 192, 'text-anchor': 'end' }, 'tokens before'));
    // upper branch: norm, B, back to the stream
    s.append(line([[X, 150], [MX, 150], [MX, 134]]), head(MX, 126, 'up'), ...box(BX + 15, 104, 60, 22, 'norm'), line([[MX, 104], [MX, 92]]), head(MX, 84, 'up'),
      ...box(BX, 46, 90, 38, 'B', 'big'), line([[BX, 65], [X + 21, 65]]), head(X + 12, 65, 'left'), ...plus(X, 65));
    // C: the stream where it runs past A
    s.append(line([[X - 8, 252], [X - 32, 252]], 'ln lead'), sv('text', { class: 'lt', x: X - 44, y: 258, 'text-anchor': 'middle' }, 'C'));
    return el('div', { class: 'qz-fig' }, s);
  }
  function block(bk) {
    if (typeof bk === 'string') return html(bk, 'p');
    if (bk.vecs) return el('div', { class: 'qz-vecs' }, bk.vecs.map(([name, token, v]) => el('div', { class: 'qz-vec' }, html(name, 'span', 'qz-vn'), token ? el('span', { class: 'tok', text: token }) : null, el('span', { class: 'qz-vv', text: '= ' + (v.length === 1 ? n(v[0]) : vt(v)) }))));
    if (bk.mat) return matrix(bk);
    if (bk.bars) return bars(bk.bars);
    if (bk.block) return blockDiagram();
    return null;
  }

  figure('fig-practice', (root) => {
    const body = $('.fig-body', root);
    let mode = 'mixed', tasks = [], at = 0, results = [], answer = null, checked = false;
    const top = el('div', { class: 'qz-top' });
    const card = el('div', { class: 'qz-card' });
    body.append(top, card);

    function newSet(m) {
      if (m) mode = m;
      const seed = Math.floor(Math.random() * 2147483000);
      tasks = Q.plan(mode, Paper.rng(seed)).map((id, i) => Q.make(id, seed + 101 * (i + 1)));
      at = 0; results = [];
      open();
    }
    function open(focus) {
      const t = tasks[at];
      checked = false;
      answer = !t ? null : t.kind === 'num' ? t.fields.map(() => '') : t.kind === 'single' ? null : t.kind === 'multi' ? [] : t.kind === 'order' ? t.shown.slice() : t.pairs.map(() => null);
      draw(focus);
    }
    const ready = (t) => (t.kind === 'num' ? answer.every((x) => String(x).trim() !== '') : t.kind === 'single' ? answer != null : t.kind === 'match' ? answer.every((x) => x != null) : true);

    function drawTop() {
      clear(top);
      const done = results.filter(Boolean).length, total = results.reduce((s, r) => s + (r ? r.score : 0), 0);
      top.append(
        el('div', { class: 'seg', role: 'group', 'aria-label': 'Which tasks' }, Object.keys(Q.MODES).map((m) => el('button', { type: 'button', 'aria-pressed': m === mode ? 'true' : 'false', data: { qk: 'mode-' + m }, text: Q.MODES[m].label,
          onclick: () => { newSet(m); focusKey('mode-' + m); } }))),
        el('div', { class: 'qz-prog', 'aria-live': 'polite' }, at < tasks.length ? 'Task ' + (at + 1) + ' of ' + tasks.length : 'Set finished', el('span', { class: 'qz-dots', 'aria-hidden': 'true' },
          tasks.map((_, i) => el('i', { class: results[i] ? (results[i].score >= 0.999 ? 'full' : results[i].score > 0 ? 'half' : 'none') : i === at ? 'now' : '' }))),
          el('span', { class: 'qz-pts', text: pts(total) + ' of ' + done + (done === 1 ? ' point' : ' points') })),
        el('button', { type: 'button', class: 'btn small', text: 'New set', data: { qk: 'new' }, onclick: () => { newSet(); focusKey('new'); } }));
    }
    const focusKey = (k) => { const b = body.querySelector('[data-qk="' + k + '"]'); if (b) b.focus({ preventScroll: true }); };
    const focusFirst = () => { const b = card.querySelector('.qz-ans input, .qz-ans select, .qz-ans button:not([disabled]), [data-qk="again"]'); if (b) b.focus({ preventScroll: true }); };

    function draw(focus) {
      drawTop();
      clear(card);
      if (at >= tasks.length) return summary();
      const t = tasks[at], K = KIND[t.kind], res = results[at];
      const checkBtn = el('button', { type: 'button', class: 'btn primary', text: 'Check the answer', data: { qk: 'check' }, disabled: !ready(t), onclick: check });
      const refresh = () => { checkBtn.disabled = !ready(t); };
      card.append(el('div', { class: 'qz-kind' }, el('b', { text: K[0] }), el('i', { lang: 'no', text: K[1] }), t.hard ? el('span', { class: 'qz-tag', text: 'meant to be hard' }) : null, t.figure ? el('span', { class: 'qz-tag', text: 'read the figure' }) : null,
        el('span', { class: 'qz-topic', text: t.topic })));
      card.append(el('div', { class: 'qz-q' }, t.q.map(block)));
      if (!checked) card.append(el('p', { class: 'qz-how muted', text: K[2] }));

      // ---- the answer
      const ans = el('div', { class: 'qz-ans qz-' + t.kind });
      if (t.kind === 'num') {
        t.fields.forEach((fl, i) => {
          const id = 'qz-in-' + i, ok = checked && res.ok[i];
          const inp = el('input', { type: 'text', inputmode: 'decimal', autocomplete: 'off', id, class: 'qz-in' + (checked ? (ok ? ' ok' : ' no') : ''), value: answer[i], disabled: checked, data: { qk: 'in' + i } });
          inp.addEventListener('input', () => { answer[i] = inp.value; refresh(); });
          inp.addEventListener('keydown', (e) => { if (e.key === 'Enter' && ready(t)) check(); });
          ans.append(el('div', { class: 'qz-field' }, el('label', { for: id, text: fl.label }), inp,
            checked ? el('span', { class: 'qz-mark ' + (ok ? 'ok' : 'no') }, ok ? 'Right' : ['Not right. Answer: ', el('b', { text: Q.shown(fl) })]) : null));
        });
      } else if (t.kind === 'single' || t.kind === 'multi') {
        const type = t.kind === 'single' ? 'radio' : 'checkbox';
        t.options.forEach((o, i) => {
          const picked = t.kind === 'single' ? answer === i : answer.includes(i);
          const inp = el('input', { type, name: 'qz-opt', id: 'qz-o' + i, checked: picked, disabled: checked, data: { qk: 'opt' + i } });
          inp.addEventListener('change', () => { if (t.kind === 'single') answer = i; else if (inp.checked) answer.push(i); else answer = answer.filter((x) => x !== i); refresh(); });
          const state = !checked ? '' : o.ok && picked ? ' ok' : !o.ok && picked ? ' no' : o.ok ? ' miss' : '';
          ans.append(el('label', { class: 'qz-opt' + state, for: 'qz-o' + i }, inp, el('span', { class: 'qz-opt-t' }, html(o.t),
            checked && state ? el('span', { class: 'qz-opt-n' }, state === ' ok' ? (t.kind === 'multi' ? 'Right, +1' : 'Right') : state === ' no' ? (t.kind === 'multi' ? 'Wrong, −1' : 'Not right') : (t.kind === 'multi' ? 'Right, but not ticked' : 'This is the right one')) : null,
            checked && !o.ok && o.why ? el('span', { class: 'qz-opt-why' }, html(o.why)) : null)));
        });
      } else if (t.kind === 'order') {
        const list = el('ol', { class: 'qz-order' });
        answer.forEach((item, pos) => {
          const move = (d) => () => { const a = answer.slice(); [a[pos], a[pos + d]] = [a[pos + d], a[pos]]; answer = a; draw('mv' + (pos + d) + (d < 0 ? 'u' : 'd')); };
          const ok = checked && res.ok[pos];
          list.append(el('li', { class: checked ? (ok ? 'ok' : 'no') : '' }, html(t.items[item], 'span', 'qz-order-t'),
            checked ? el('span', { class: 'qz-mark ' + (ok ? 'ok' : 'no'), text: ok ? 'Right place' : 'Belongs at ' + (item + 1) }) :
              el('span', { class: 'qz-move' },
                el('button', { type: 'button', class: 'btn small', disabled: pos === 0, 'aria-label': 'Move step ' + (pos + 1) + ' up', data: { qk: 'mv' + pos + 'u' }, onclick: move(-1), text: '↑' }),
                el('button', { type: 'button', class: 'btn small', disabled: pos === answer.length - 1, 'aria-label': 'Move step ' + (pos + 1) + ' down', data: { qk: 'mv' + pos + 'd' }, onclick: move(1), text: '↓' }))));
        });
        ans.append(list);
      } else {
        t.pairs.forEach((p, i) => {
          const id = 'qz-m' + i, ok = checked && res.ok[i];
          const sel = el('select', { id, class: 'sel qz-sel' + (checked ? (ok ? ' ok' : ' no') : ''), disabled: checked, data: { qk: 'sel' + i } }, el('option', { value: '', text: 'Choose…' }),
            t.right.map((k) => el('option', { value: String(k), selected: answer[i] === k, html: t.pairs[k][1] })));
          sel.addEventListener('change', () => { answer[i] = sel.value === '' ? null : Number(sel.value); refresh(); });
          ans.append(el('div', { class: 'qz-pair' }, el('label', { for: id, html: p[0] }), sel, checked && !ok ? el('span', { class: 'qz-mark no' }, 'Belongs with: ', html(p[1], 'b')) : checked ? el('span', { class: 'qz-mark ok', text: 'Right' }) : null));
        });
      }
      card.append(ans);

      // ---- after marking: points, the working, where to read
      if (checked) {
        const sc = res.score, last = at === tasks.length - 1;
        card.append(el('div', { class: 'qz-res ' + (sc >= 0.999 ? 'ok' : sc > 0 ? 'half' : 'no'), role: 'status' },
          el('b', { text: sc >= 0.999 ? 'Right.' : sc > 0 ? 'Partly right.' : 'Not right.' }), ' ' + pts(sc) + ' of 1 point.',
          t.kind === 'multi' ? ' ' + res.right + ' right ' + (res.right === 1 ? 'tick' : 'ticks') + ', ' + res.wrong + ' wrong, of ' + t.options.filter((o) => o.ok).length + ' to find.' : ''));
        if (t.why.length) card.append(el('div', { class: 'qz-why' }, el('div', { class: 'qz-why-h', text: t.kind === 'num' ? 'How to work it out' : 'Why' }), t.why.map(block)));
        card.append(el('div', { class: 'qz-next' },
          el('button', { type: 'button', class: 'btn primary', data: { qk: 'next' }, text: last ? 'See the result' : 'Next task', onclick: () => { at++; open(); focusFirst(); } }),
          el('a', { class: 'qz-read', href: '#' + t.sec, text: 'Read it again: ' + SECTION[t.sec] })));
      } else {
        card.append(el('div', { class: 'qz-next' }, checkBtn, el('button', { type: 'button', class: 'btn', data: { qk: 'skip' }, text: 'Skip', onclick: () => { results[at] = { score: 0, skipped: true }; at++; open(); focusFirst(); } })));
      }
      if (focus) focusKey(focus);
    }

    function check() {
      const t = tasks[at];
      if (!ready(t)) return;
      results[at] = Q.grade(t, answer);
      checked = true;
      draw('next');
    }

    function summary() {
      const total = results.reduce((s, r) => s + (r ? r.score : 0), 0);
      const weak = [];
      tasks.forEach((t, i) => { if (results[i] && results[i].score < 0.999 && !weak.includes(t.sec)) weak.push(t.sec); });
      card.append(el('div', { class: 'qz-sum' },
        el('div', { class: 'qz-sum-n' }, el('b', { text: pts(total) }), ' of ' + tasks.length + ' points'),
        el('ol', { class: 'qz-sum-l' }, tasks.map((t, i) => el('li', { class: results[i].score >= 0.999 ? 'ok' : results[i].score > 0 ? 'half' : 'no' },
          el('span', { class: 'qz-sum-k', text: KIND[t.kind][0] }), el('span', { text: t.topic }), el('span', { class: 'num', text: results[i].skipped ? 'skipped' : pts(results[i].score) })))),
        weak.length ? el('p', null, 'Worth reading again: ', weak.map((s, i) => [i ? ', ' : '', el('a', { href: '#' + s, text: SECTION[s] })]), '.') : el('p', { text: 'Everything right. A new set has new numbers and other questions.' }),
        el('div', { class: 'qz-next' }, el('button', { type: 'button', class: 'btn primary', data: { qk: 'again' }, text: 'New set', onclick: () => { newSet(); focusFirst(); } }))));
    }

    // a way for the tests (and the curious) to open one particular task
    App.practice = { show(id, seed) { tasks = [Q.make(id, seed)]; at = 0; results = []; open(); }, state: () => ({ answer, checked, results, at, n: tasks.length }) };
    newSet();
    return null;
  });
})();
