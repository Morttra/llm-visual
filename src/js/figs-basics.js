/* ---------------------------------------------------------------------------
   The sticky prompt bar and the figures of sections 1 to 3:
   the next-token keyboard, tokens and byte-pair encoding, embeddings.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, tip, tipRows, vocab, stoi, S, set, figure, tok, CFG } = App;
  const G = World.groups;

  const PRESETS = [
    ['Look it up', '<s> Kari likes milk . Ola likes juice . Kari orders'],
    ['The other person', '<s> Kari likes milk . Ola likes juice . Ola orders'],
    ['Drink or animals?', '<s> Kari likes milk . Kari keeps goats . Ola likes juice . Kari feeds'],
    ['Nothing to look up', '<s> Ola likes juice . Kari orders'],
    ['Text beats habit', '<s> Kari likes cocoa . Kari orders'],
    ['A longer story', '<s> Nora keeps bees . Lars likes cocoa . Nora likes water . Lars keeps pigs . Emil likes tea . Nora orders'],
    ['Which verb?', '<s> Kari likes milk . Ola keeps hens . Kari'],
    ['Who is next?', '<s> Kari likes milk . Ola keeps hens .'],
    ['Empty', '<s>'],
  ];
  App.PRESETS = PRESETS;

  /** One sentence on what kind of decision the model faces, according to the true rules. */
  function why(ctx) {
    const r = ctx.rules;
    const b = (t) => el('b', { text: t });
    if (!r.ok) return { off: true, nodes: ['The model never saw a story like this in training: ', r.error.replace(/\.$/, ''), '. It will still answer, but do not expect sense.'] };
    const thing = (rel) => (rel === 'drink' ? 'drink' : 'animals');
    switch (r.kind) {
      case 'done': return { nodes: ['The story has ended. Remove the last token to carry on.'] };
      case 'dot': return { nodes: ['A sentence is four tokens long, so the next token has to be the ', b('full stop'), '.'] };
      case 'name': return { nodes: ['A new sentence starts with a ', b('name'), '. People already in the story are twice as likely',
        r.dist['<end>'] ? ', and the story may also end here.' : '.'] };
      case 'verb': return { nodes: ['A ', b('verb'), ' comes next. Which ones fit depends on what the story has already said about ', r.name, '.'] };
      case 'fact': return { nodes: ['Nothing has been said about ', r.name, '’s ', thing(r.rel), ' yet, so after “', r.verb, '” any of the six can follow. ', b('A free choice.')] };
      case 'recall': return { nodes: ['The story already said that ', r.name, ' ', World.STATE_VERB[r.rel] === ctx.words[r.source - 1] ? ctx.words[r.source - 1] : 'has', ' ',
        b(ctx.words[r.source]), '. ', b('The answer is in the text'), ' (token ' + (r.source + 1) + '), and the model has to find it.'] };
      case 'prior': return { nodes: ['The story never said what ', r.name, ' ', r.rel === 'drink' ? 'drinks' : 'keeps', '. ',
        b('The model can only fall back on habit'), ': in the stories it was trained on, ', r.name, ' ', r.verb === 'orders' ? 'ordered' : 'fed', ' ', r.fav, ' 80% of the time.'] };
      default: return { nodes: [] };
    }
  }
  App.why = why;

  // ------------------------------------------------------------ prompt bar
  figure('promptbar', (root) => {
    const inner = $('.promptbar-in', root);
    const toks = el('div', { class: 'pb-toks' });
    const next = el('div', { class: 'pb-next' });
    const flags = el('div', { class: 'pb-ctl' });
    const sel = el('select', { class: 'sel', id: 'pb-preset', 'aria-label': 'Load an example prompt',
      onchange: () => { if (sel.value !== '') { App.setPrompt(PRESETS[+sel.value][1]); } } },
      el('option', { value: '', text: 'Examples' }),
      PRESETS.map((p, i) => el('option', { value: i, text: p[0] })));
    const undo = el('button', { class: 'btn small', type: 'button', text: 'Undo', 'aria-label': 'Remove the last token', onclick: () => App.backspace() });
    flags.className = 'pb-ctl pb-flags';
    inner.append(el('span', { class: 'pb-label', text: 'Prompt' }), toks, next, flags, el('div', { class: 'pb-ctl' }, undo, sel, el('a', { class: 'pb-top', href: '#top', text: 'Contents' })));
    return (ctx) => {
      clear(toks).append(...App.promptRow(ctx, 'pb'));
      toks.scrollLeft = toks.scrollWidth;
      clear(next);
      if (!ctx.ended) {
        next.append(el('span', { class: 'pb-next-l', text: 'next' }), tok(ctx.top, { cls: 'ghost' }), el('b', { text: fmt.pct(ctx.next[ctx.top]) }));
      }
      clear(flags);
      if (!ctx.intact) {
        const n = ctx.S.off.size + Object.keys(ctx.S.offAt).length;
        flags.append(el('button', { class: 'pb-flag', type: 'button', text: 'Switch ' + n + (n === 1 ? ' part' : ' parts') + ' back on',
          onclick: () => set({ off: new Set(), offAt: {} }) }));
      }
      if (!ctx.trained) {
        flags.append(el('button', { class: 'pb-flag', type: 'button', text: 'Leave training step ' + fmt.int(ctx.model.step),
          onclick: () => set({ ckpt: App.LAST }) }));
      }
      undo.disabled = ctx.T <= 1;
      const cur = PRESETS.findIndex((p) => p[1] === ctx.words.join(' '));
      sel.value = cur < 0 ? '' : String(cur);
    };
  });

  // --------------------------------------------------- Figure 1: keyboard
  figure('fig-keyboard', (root) => {
    const body = $('.fig-body', root);
    const prompt = el('div', { class: 'kb-prompt', 'aria-label': 'The prompt so far' });
    const whyEl = el('p', { class: 'kb-why', 'aria-live': 'polite' });
    const rows = el('div', { class: 'kb-rows' });
    const groups = [['People', G.names], ['Verbs', G.verbs], ['Drinks', G.drinks], ['Animals', G.animals], ['Marks', ['.', '<end>']]];
    const keys = {};
    for (const [label, words] of groups) {
      const kr = el('div', { class: 'kb-keys' });
      for (const w of words) {
        const id = stoi[w];
        const k = el('button', { class: 'key' + (w === '<end>' ? ' special' : ''), type: 'button', data: { fk: 'key' + id },
          onclick: () => App.append(id) },
          el('span', { class: 'key-w', text: w }), el('span', { class: 'key-p' }),
          el('span', { class: 'key-m' }, el('i'), el('u')));
        tip(k, () => {
          const c = App.ctx; const r = c.rules;
          const truth = r.ok && r.kind !== 'done' ? 'rules of the toy language: ' + fmt.pct(r.dist[w] || 0) : null;
          return tipRows(fmt.pct1(c.next[id]), 'model’s probability for “' + w + '”', truth);
        });
        keys[id] = k; kr.append(k);
      }
      rows.append(el('div', { class: 'kb-row' }, el('div', { class: 'kb-lab', text: label }), kr));
    }
    let timer = null, mine = '';
    const stop = () => { if (timer) { clearInterval(timer); timer = null; write.textContent = 'Write to the end'; } };
    const pick = el('button', { class: 'btn primary', type: 'button', text: 'Let the model pick',
      onclick: () => { stop(); const c = App.ctx; App.append(App.draw(App.shape(c.tr.logits[c.T - 1]).p)); } });
    const best = el('button', { class: 'btn', type: 'button', text: 'Take the likeliest',
      onclick: () => { stop(); App.append(App.ctx.top); } });
    const write = el('button', { class: 'btn', type: 'button', text: 'Write to the end',
      onclick: () => {
        if (timer) return stop();
        write.textContent = 'Stop';
        mine = S.ids.join();
        timer = setInterval(() => {
          // stop at the end of the story, or as soon as the prompt was changed from elsewhere
          if (!App.canAppend() || S.ids.join() !== mine) return stop();
          const c = App.ctx; App.append(App.draw(App.shape(c.tr.logits[c.T - 1]).p));
          mine = S.ids.join();
        }, 220);
      } });
    const undo = el('button', { class: 'btn', type: 'button', text: 'Undo', onclick: () => { stop(); App.backspace(); } });
    const reset = el('button', { class: 'btn', type: 'button', text: 'Start over', onclick: () => { stop(); App.setPrompt('<s>'); } });
    const legend = el('div', { class: 'legend' },
      el('span', null, el('i', { style: { background: 'var(--ink)' } }), 'model'),
      el('span', null, el('i', { style: { background: 'var(--q)', width: '3px' } }), 'true rules'));
    body.append(prompt, whyEl, rows,
      el('div', { class: 'kb-foot' }, el('div', { class: 'btn-row' }, pick, best, write, undo, reset), legend));

    return (ctx) => {
      clear(prompt).append(...App.promptRow(ctx, 'kbp'), ctx.ended ? null : el('span', { class: 'kb-caret', 'aria-hidden': 'true' }));
      const w = why(ctx);
      clear(whyEl).append(...w.nodes);
      whyEl.classList.toggle('off', !!w.off);
      const r = ctx.rules;
      const can = App.canAppend();
      for (const id in keys) {
        const k = keys[id], p = ctx.next[id];
        k.disabled = !can;
        k.classList.toggle('hot', p >= 0.2);
        k.classList.toggle('cold', p < 0.005);
        k.children[1].textContent = fmt.pct(p);
        k.children[2].children[0].style.width = (p * 100).toFixed(2) + '%';
        const truth = r.ok && r.kind !== 'done' ? r.dist[vocab[id]] : undefined;
        const u = k.children[2].children[1];
        u.style.display = truth ? '' : 'none';
        if (truth) u.style.left = 'min(' + (truth * 100).toFixed(2) + '%, 100% - 1px)';
      }
      pick.disabled = best.disabled = write.disabled = !can && !timer;
      undo.disabled = ctx.T <= 1;
    };
  });
})();

/* ---------------- sections 2 and 3: tokens, BPE, embeddings ---------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, tip, tipRows, vocab, stoi, S, set, figure, tok, vec, CFG } = App;
  const G = World.groups;

  // -------------------------------------------- Figure 2: tokens and ids
  figure('fig-tokens', (root) => {
    const body = $('.fig-body', root);
    const line = el('p', { class: 'tk-line' });
    const row = el('div', { class: 'tk-row' });
    const voc = el('div', { class: 'vocab' });
    const cells = vocab.map((w, i) => el('div', { class: 'vocab-cell' }, el('span', { class: 'vid', text: i }), el('span', { text: w })));
    voc.append(...cells);
    body.append(el('div', { class: 'fig-h', text: 'Text' }), line,
      el('div', { class: 'fig-h', text: 'Tokens, and the number of each' }), el('div', { style: { height: '8px' } }), row,
      el('div', { class: 'fig-h', text: 'The vocabulary: all ' + vocab.length + ' tokens the model knows' }), voc);
    const mark = (id, on) => { cells[id].classList.toggle('hl', on); };
    return (ctx) => {
      line.textContent = ctx.words.slice(1).join(' ').replace(/ \./g, '.');
      clear(row);
      ctx.S.ids.forEach((id) => {
        const c = el('div', { class: 'tk-cell', tabindex: 0 }, tok(id), el('span', { class: 'tk-id', text: id }));
        c.addEventListener('pointerenter', () => mark(id, true));
        c.addEventListener('pointerleave', () => mark(id, false));
        c.addEventListener('focus', () => mark(id, true));
        c.addEventListener('blur', () => mark(id, false));
        row.append(c);
      });
      const used = new Set(ctx.S.ids);
      cells.forEach((c, i) => { c.classList.toggle('used', used.has(i)); c.classList.remove('hl'); });
    };
  });

  // -------------------------------------------- Figure 3: byte-pair encoding
  figure('fig-bpe', (root) => {
    const body = $('.fig-body', root);
    const DEFAULT = 'low low low lower lower lowest new new newer newest wide wider widest';
    let words, merges, base, last;
    const input = el('textarea', { class: 'bpe-in', id: 'bpe-text', rows: 2, spellcheck: 'false', 'aria-label': 'Text to learn the tokens from' });
    input.value = DEFAULT;
    const tryIn = el('input', { class: 'bpe-try', id: 'bpe-try', type: 'text', value: 'slowest', spellcheck: 'false', 'aria-label': 'A word to cut into tokens' });
    const text = el('div', { class: 'bpe-text' });
    const stats = el('div', { class: 'bpe-stats' });
    const next = el('span', { class: 'bpe-next', 'aria-live': 'polite' });
    const mlist = el('div', { class: 'bpe-merges' });
    const tryOut = el('div', { class: 'bpe-word', style: { flexWrap: 'wrap' } });
    const one = el('button', { class: 'btn primary', type: 'button', text: 'Merge the most frequent pair', onclick: () => step(1) });
    const five = el('button', { class: 'btn', type: 'button', text: 'Do 5 merges', onclick: () => step(5) });
    const reset = el('button', { class: 'btn', type: 'button', text: 'Start again', onclick: () => init() });

    function init() { words = BPE.split(input.value); base = BPE.vocabOf(words).size; merges = []; last = null; draw(); }
    function step(n) {
      for (let i = 0; i < n; i++) {
        const p = BPE.pairs(words);
        if (!p || p.n < 2) break;
        words = BPE.merge(words, p.a, p.b); merges.push(p); last = p.a + p.b;
      }
      draw();
    }
    function draw() {
      clear(text);
      for (const w of words) text.append(el('span', { class: 'bpe-word' }, w.map((s) => el('span', { class: s === last ? 'new' : null, text: s }))));
      const p = BPE.pairs(words);
      const can = p && p.n >= 2;
      one.disabled = five.disabled = !can;
      clear(next);
      if (can) next.append('Most frequent pair now: ', el('b', { class: 'mono', text: p.a + ' + ' + p.b }), ', ' + p.n + ' times');
      else next.append(words.length ? 'No pair occurs twice any more. Nothing left to merge.' : 'Type some text above.');
      clear(stats).append(
        el('span', null, 'Text length: ', el('b', { text: BPE.size(words) }), ' tokens'),
        el('span', null, 'Vocabulary: ', el('b', { text: base + merges.length }), ' tokens (' + base + ' characters + ' + merges.length + ' merges)'));
      clear(mlist);
      if (!merges.length) mlist.append(el('span', { class: 'muted', text: 'None yet.' }));
      merges.forEach((m, i) => {
        const piece = el('span', { class: 'bpe-piece' + (i === merges.length - 1 ? ' new' : ''), text: m.a + m.b, tabindex: 0 });
        tip(piece, () => tipRows(m.a + ' + ' + m.b, 'merge ' + (i + 1) + ', the pair occurred ' + m.n + ' times'));
        mlist.append(piece);
      });
      drawTry();
    }
    function drawTry() {
      clear(tryOut);
      const w = tryIn.value.trim().split(/\s+/)[0] || '';
      if (!w) return;
      const pieces = BPE.encode(w, merges);
      tryOut.append(...pieces.map((s) => el('span', { text: s })), el('span', { style: { background: 'transparent' }, class: 'muted',
        text: pieces.length + (pieces.length === 1 ? ' token' : ' tokens') }));
    }
    input.addEventListener('input', init);
    tryIn.addEventListener('input', drawTry);
    body.append(
      el('label', { class: 'fig-h', for: 'bpe-text', text: 'Text to learn from (edit it)' }), el('div', { style: { height: '6px' } }), input,
      el('div', { class: 'bpe-ctl' }, one, five, reset, next),
      el('div', { class: 'fig-h', text: 'The text, cut into the current tokens' }), text, stats,
      el('div', { class: 'fig-h', text: 'Tokens added by merging, in order' }), mlist,
      el('label', { class: 'fig-h', for: 'bpe-try', text: 'Try a word that is not in the text' }),
      el('div', { class: 'bpe-tryrow' }, tryIn, tryOut));
    init();
    step(7);
    return null;
  });

  // ------------------------------------------------ small linear algebra
  /** Project rows onto their two leading principal components. */
  function pca2(rows) {
    const n = rows.length, d = rows[0].length;
    const mean = new Float64Array(d);
    for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j] / n;
    const X = rows.map((r) => Float64Array.from(r, (v, j) => v - mean[j]));
    const C = Array.from({ length: d }, () => new Float64Array(d));
    for (const r of X) for (let a = 0; a < d; a++) { const ra = r[a]; if (ra) for (let b = 0; b < d; b++) C[a][b] += ra * r[b]; }
    let total = 0; for (let a = 0; a < d; a++) total += C[a][a];
    const comps = [], share = [];
    for (let k = 0; k < 2; k++) {
      let v = Float64Array.from({ length: d }, (_, i) => Math.sin(i * 1.7 + k) + 0.3);
      let lam = 0;
      for (let it = 0; it < 300; it++) {
        const w = new Float64Array(d);
        for (let a = 0; a < d; a++) { let s = 0; for (let b = 0; b < d; b++) s += C[a][b] * v[b]; w[a] = s; }
        for (const u of comps) { let dot = 0; for (let a = 0; a < d; a++) dot += w[a] * u[a]; for (let a = 0; a < d; a++) w[a] -= dot * u[a]; }
        lam = Math.hypot(...w);
        if (lam < 1e-12) break;
        for (let a = 0; a < d; a++) v[a] = w[a] / lam;
      }
      comps.push(v); share.push(lam / total);
    }
    const pts = X.map((r) => comps.map((u) => { let s = 0; for (let a = 0; a < d; a++) s += r[a] * u[a]; return s; }));
    return { pts, share };
  }
  const cosine = (a, b) => { let ab = 0, aa = 0, bb = 0; for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.sqrt(aa * bb); };
  App.pca2 = pca2; App.cosine = cosine;

  // -------------------------------------------- Figure 4: embedding table
  figure('fig-embed', (root) => {
    const body = $('.fig-body', root);
    let sel = stoi.milk;
    const table = el('div', { class: 'emb-table' });
    const map = el('div');
    const nbs = el('div', { class: 'nb-list' });
    const nbTitle = el('div', { class: 'fig-h' });
    body.append(el('div', { class: 'emb' }, el('div', null, el('div', { class: 'fig-h', text: 'Token and its vector (' + CFG.d_model + ' numbers)' }), el('div', { style: { height: '8px' } }), table),
      el('div', { class: 'emb-side' }, el('div', null, el('div', { class: 'fig-h', text: 'All ' + vocab.length + ' vectors, seen from their two widest directions' }), map),
        el('div', null, nbTitle, el('div', { style: { height: '8px' } }), nbs))));
    const shapeOf = (w) => ({ name: 'circle', verb: 'square', drink: 'tri', animal: 'diamond', special: 'cross' })[World.groupOf(w)];
    function marker(kind, x, y, cls) {
      const r = 4.2;
      if (kind === 'circle') return sv('circle', { cx: x, cy: y, r, class: cls });
      if (kind === 'square') return sv('rect', { x: x - r + 0.4, y: y - r + 0.4, width: 2 * r - 0.8, height: 2 * r - 0.8, class: cls });
      if (kind === 'tri') return sv('path', { d: `M${x} ${y - r - 0.6}L${x + r + 0.4} ${y + r - 0.4}L${x - r - 0.4} ${y + r - 0.4}Z`, class: cls });
      if (kind === 'diamond') return sv('path', { d: `M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z`, class: cls });
      return sv('path', { d: `M${x - r} ${y - r}L${x + r} ${y + r}M${x - r} ${y + r}L${x + r} ${y - r}`, class: cls, stroke: 'var(--ink-2)', 'stroke-width': 1.8, fill: 'none' });
    }
    let lastModel = null, rows = null, proj = null, max = 1;
    return (ctx) => {
      const m = ctx.model;
      if (m !== lastModel) {
        lastModel = m;
        rows = vocab.map((_, i) => Float64Array.from(m.W.tok.data.subarray(i * m.D, i * m.D + m.D)));
        proj = pca2(rows);
        max = App.robustMax(rows);
      }
      const used = new Set(ctx.S.ids);
      clear(table);
      // two columns: people, verbs and marks on the left, drinks and animals on the right
      const cols = [[...G.names, ...G.verbs, '.', '<s>', '<end>'], [...G.drinks, ...G.animals]];
      const tableRows = [];
      for (let r = 0; r < cols[0].length; r++) for (const c of cols) tableRows.push(c[r]);
      for (const w of tableRows) {
        if (w === undefined) { table.append(el('span')); continue; }
        const id = stoi[w];
        const b = el('button', { type: 'button', class: 'emb-row' + (used.has(id) ? ' used' : '') + (id === sel ? ' sel' : ''), data: { fk: 'emb' + id },
          'aria-pressed': id === sel ? 'true' : 'false', onclick: () => { sel = id; App.set({}); } },
          el('span', { class: 'emb-w', text: w }), vec(rows[id], { max, h: 22, bw: 3, name: 'embedding of ' + w }));
        table.append(b);
      }
      // map
      const W = 380, H = 300, pad = 26;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of proj.pts) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
      const sx = (v) => pad + ((v - x0) / (x1 - x0)) * (W - 2 * pad - 34);
      const sy = (v) => H - pad - ((v - y0) / (y1 - y0)) * (H - 2 * pad);
      const svg = sv('svg', { class: 'emb-map', viewBox: `0 0 ${W} ${H}`, width: '100%', role: 'img', 'aria-label': 'Map of token vectors' });
      svg.append(sv('line', { class: 'axis', x1: sx(0), x2: sx(0), y1: 8, y2: H - 8 }), sv('line', { class: 'axis', x1: 8, x2: W - 8, y1: sy(0), y2: sy(0) }));
      const placed = [];
      const idsByX = vocab.map((_, i) => i).sort((a, b) => proj.pts[a][0] - proj.pts[b][0]);
      for (const i of idsByX) {
        const w = vocab[i], x = sx(proj.pts[i][0]), y = sy(proj.pts[i][1]);
        const tw = w.length * 6.7 + 4;
        const cand = [[x + 8, y + 4, 'start'], [x - 8, y + 4, 'end'], [x, y - 9, 'middle'], [x, y + 16, 'middle'], [x + 8, y - 6, 'start'], [x + 8, y + 13, 'start']];
        let best = cand[0];
        for (const c of cand) {
          const bx = c[2] === 'start' ? c[0] : c[2] === 'end' ? c[0] - tw : c[0] - tw / 2;
          const box = [bx, c[1] - 10, bx + tw, c[1] + 3];
          const hit = placed.some((p) => !(box[2] < p[0] || box[0] > p[2] || box[3] < p[1] || box[1] > p[3])) || box[0] < 2 || box[2] > W - 2 || box[1] < 2 || box[3] > H - 2;
          if (!hit) { best = c; placed.push(box); break; }
          if (c === cand[cand.length - 1]) placed.push(box);
        }
        const g = sv('g', { tabindex: 0, style: { cursor: 'pointer' }, role: 'button', 'aria-label': w });
        g.append(sv('circle', { cx: x, cy: y, r: 12, fill: 'transparent' }), marker(shapeOf(w), x, y, 'pt' + (i === sel ? ' sel' : '')),
          sv('text', { x: best[0], y: best[1], 'text-anchor': best[2], class: i === sel ? 'sel' : null, text: w }));
        g.addEventListener('click', () => { sel = i; App.set({}); });
        g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sel = i; App.set({}); } });
        svg.append(g);
      }
      clear(map).append(svg, el('div', { class: 'legend' },
        ...[['circle', 'person'], ['square', 'verb'], ['tri', 'drink'], ['diamond', 'animals'], ['cross', 'mark']].map(([k, t]) => {
          const s = sv('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true', style: { verticalAlign: '-2px', marginRight: '4px' } });
          s.append(marker(k, 7, 7, 'pt')); s.firstChild.setAttribute('fill', 'var(--ink-2)');
          return el('span', null, s, t);
        })));
      // neighbours
      nbTitle.textContent = 'Closest to “' + vocab[sel] + '” (cosine similarity)';
      const sims = vocab.map((w, i) => [i, cosine(rows[sel], rows[i])]).filter((x) => x[0] !== sel).sort((a, b) => b[1] - a[1]).slice(0, 5);
      clear(nbs);
      for (const [i, c] of sims) {
        const bar = el('div', { class: 'dbar' }, el('u'), el('i', { style: c >= 0 ? { left: '50%', width: (c * 50) + '%' } : { left: (50 + c * 50) + '%', width: (-c * 50) + '%' } }));
        nbs.append(el('div', { class: 'nb' }, el('span', { class: 'nb-w', text: vocab[i] }), bar, el('span', { class: 'nb-v', text: fmt.signed(c, 2) })));
      }
    };
  });

  // -------------------------------------------- Figure 5: token + position
  figure('fig-position', (root) => {
    const body = $('.fig-body', root);
    const row = el('div', { class: 'tokrow' });
    const sum = el('div', { class: 'sum' });
    body.append(el('div', { class: 'fig-h', text: 'Pick a token' }), el('div', { style: { height: '8px' } }), row, sum);
    return (ctx) => {
      const { tr, pos, words } = ctx;
      clear(row);
      words.forEach((w, i) => row.append(tok(w, { button: true, fk: 'pos' + i, cls: i === pos ? 'reader' : '', onclick: () => set({ pos: i }) })));
      const max = App.maxAbs(tr.tokEmb, tr.posEmb, tr.x0);
      const big = { max, h: 40, bw: 5, gap: 2 };
      clear(sum).append(
        el('div', { class: 'sum-l' }, el('span', { class: 'sum-op', text: ' ' }), el('span', null, 'vector for the token ', el('b', { class: 'mono', text: words[pos] }))),
        el('div', { class: 'sum-v' }, vec(tr.tokEmb[pos], { ...big, name: 'token vector' })),
        el('div', { class: 'sum-l' }, el('span', { class: 'sum-op', text: '+' }), el('span', null, 'vector for ', el('b', { text: 'position ' + (pos + 1) }))),
        el('div', { class: 'sum-v' }, vec(tr.posEmb[pos], { ...big, name: 'position vector' })),
        el('div', { class: 'sum-rule' }),
        el('div', { class: 'sum-l' }, el('span', { class: 'sum-op', text: '=' }), el('span', null, el('b', { text: 'what the first layer receives' }))),
        el('div', { class: 'sum-v' }, vec(tr.x0[pos], { ...big, name: 'input vector' })));
    };
  });
})();
