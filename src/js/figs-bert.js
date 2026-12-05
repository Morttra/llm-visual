/* ---------------------------------------------------------------------------
   Section 13, BERT: a second real model. Same blocks and same size as the
   decoder of this page, but no causal mask, and trained to restore hidden
   tokens (training/train_bert.py). The figure hides a token and puts BERT's
   answer next to what the decoder can say at the same place.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, clear, $, fmt, figure } = App;
  const { table, num, T, B } = App.cl;
  const bert = TModel.load(TB_PACK), gpt = App.getModel(App.LAST);
  const BV = TB_PACK.vocab, bstoi = {};
  BV.forEach((w, i) => { bstoi[w] = i; });
  const MASK = bstoi['[MASK]'];
  const REAL = BV.filter((w) => w !== '[MASK]');
  const story = (s) => ('<s> ' + s + ' <end>').split(' ');
  const PRESETS = [
    ['The answer comes later', story('Kari likes milk . Ola keeps hens . Kari orders milk .'), 3, 'What Kari likes is hidden. Two sentences later she orders milk, and in this language people order what they like. BERT reads on and finds it. The decoder has only “Kari likes” to go on, and after those words every drink is equally likely.'],
    ['The answer came earlier', story('Kari likes milk . Ola keeps hens . Kari orders milk .'), 11, 'Now the answer stands before the gap. This is the lookup of section 5, and both models can do it.'],
    ['Which verb?', story('Kari likes milk . Kari orders milk .'), 2, 'A drink is stated with “likes” and acted on with “orders”. The second sentence orders milk, so the first one most likely states that she likes it. Only a model that reads ahead can know that.'],
    ['Who?', story('Kari likes milk . Ola keeps hens . Kari orders milk .'), 1, 'The person who orders milk at the end is most likely the one who was said to like it.'],
    ['Nothing to go on', story('Kari likes milk . Ola keeps hens .'), 3, 'No other sentence says what Kari drinks. BERT cannot know either, and it spreads its belief evenly over the six drinks: it has learned what it cannot know.'],
    ['Only the weights know', story('Kari orders tea . Ola keeps hens .'), 3, 'Nothing in the story says what Kari drinks, but she orders without it having been stated, and then the language follows her habit. Like the decoder in section 12, BERT has stored that habit in its weights.'],
  ];
  const top = (probs, vocab, k = 4) => Array.from(probs).map((p, i) => [vocab[i], p]).sort((a, b) => b[1] - a[1]).slice(0, k);
  const bars = (list, right) => el('div', { class: 'qz-bars' }, list.map(([w, p]) => el('div', { class: 'qz-bar' + (w === right ? ' right' : '') }, T(w), el('span', { class: 'qz-bar-t' }, el('i', { style: { width: (p * 100).toFixed(1) + '%' } })), el('span', { class: 'num', text: fmt.pct1(p) }))));
  /** One row of cells per head: how much the reading position takes from each token. */
  function attention(tr, model, reader, words, gap, visible) {
    const rows = [];
    let best = [0, 0, 0, 0];                       // the largest weight on a token after the gap
    for (let l = 0; l < model.L; l++) for (let h = 0; h < model.H; h++) {
      const a = tr.layers[l].att[h][reader];
      a.forEach((x, j) => { if (j > gap && x > best[0]) best = [x, l, h, j]; });
      rows.push(el('div', { class: 'bt-att-row' }, el('span', { text: 'L' + (l + 1) + ' H' + (h + 1) }), el('div', { class: 'bt-cells' }, words.map((_, j) => el('i', { class: (j === reader ? 'me ' : '') + (j >= visible ? 'no' : ''),
        style: j < visible ? { backgroundColor: 'color-mix(in srgb, var(--ink) ' + Math.round(a[j] * 90) + '%, var(--surface))' } : null })))));
    }
    rows.push(el('div', { class: 'bt-att-row', 'aria-hidden': 'true' }, el('span'), el('div', { class: 'bt-ticks' }, words.map((w, j) => el('span', { class: j === gap ? 'r' : '', text: j === gap ? '?' : w })))));
    return { node: el('div', { class: 'bt-att' }, rows), best };
  }

  figure('fig-bert', (root) => {
    const body = $('.fig-body', root);
    let words = PRESETS[0][1].slice(), pos = PRESETS[0][2], note = PRESETS[0][3], mode = 'one', draws = 1, fates = null;
    const sel = el('select', { class: 'sel', 'aria-label': 'Example' }, PRESETS.map((p, i) => el('option', { value: String(i), text: p[0] })));
    sel.addEventListener('change', () => { const p = PRESETS[Number(sel.value)]; words = p[1].slice(); pos = p[2]; note = p[3]; fates = null; draw(); });
    const head = el('div', { class: 'pp-top' }), main = el('div', { style: { marginTop: '16px' } });
    body.append(head, main);

    /** BERT's training recipe on this story: 15 % chosen; of those 80 % [MASK], 10 % a random token, 10 % unchanged. */
    function recipe() {
      const r = Paper.rng(977 * draws + words.length), out = new Map();
      for (let i = 1; i < words.length; i++) if (r() < 0.15) out.set(i, 0);
      if (!out.size) out.set(1 + Math.floor(r() * (words.length - 1)), 0);
      for (const i of out.keys()) { const x = r(); out.set(i, x < 0.8 ? ['mask', '[MASK]'] : x < 0.9 ? ['swap', Paper.pick(r, REAL.filter((w) => w !== words[i] && w !== '<s>'))] : ['keep', words[i]]); }
      return out;
    }

    function draw(focusKey) {
      clear(head).append(
        el('div', { class: 'seg', role: 'group', 'aria-label': 'What to hide' }, [['one', 'Hide one token'], ['train', 'Mask as in training']].map(([v, t]) => el('button', { type: 'button', 'aria-pressed': mode === v ? 'true' : 'false', data: { pk: 'mode-' + v },
          onclick: () => { mode = v; fates = null; draw('mode-' + v); }, text: t }))),
        el('div', { class: 'pp-actions' }, mode === 'train' ? el('button', { type: 'button', class: 'btn small', text: 'Choose again', data: { pk: 'again' }, onclick: () => { draws++; fates = null; draw('again'); } }) : null, sel));
      clear(main);
      if (mode === 'one') {
        const shown = words.map((w, i) => (i === pos ? '[MASK]' : w)), tr = TModel.forward(bert, shown.map((w) => bstoi[w]));
        const trG = TModel.forward(gpt, words.slice(0, pos).map((w) => App.stoi[w]));
        const pb = tr.probs[pos][bstoi[words[pos]]], pg = trG.probs[pos - 1][App.stoi[words[pos]]];
        const ab = attention(tr, bert, pos, shown, pos, words.length), ag = attention(trG, gpt, pos - 1, shown, pos, pos);
        main.append(
          el('div', { class: 'fig-h', text: 'The story. Press a token to hide it.' }), el('div', { style: { height: '6px' } }),
          el('div', { class: 'bt-row' }, words.map((w, i) => {
            if (i === 0) return T(w);
            const b = App.tok(i === pos ? '[MASK]' : w, { button: true, cls: i === pos ? 'masked' : '', label: (i === pos ? 'hidden: ' : 'hide ') + w, onclick: () => { pos = i; note = ''; draw('t' + i); } });
            b.setAttribute('data-pk', 't' + i);
            return b;
          })),
          el('div', { class: 'bt-grid' },
            el('div', { class: 'bt-card' }, el('h4', { text: 'BERT' }), el('p', { class: 'muted', text: 'reads the whole story, on both sides of the gap' }), bars(top(tr.probs[pos], BV), words[pos]), ab.node,
              el('p', { class: 'pp-cap', style: { marginTop: '10px' } }, 'The rows show where the hidden position reads from, head by head (L = layer, H = head). ',
                ab.best[0] > 0.2 ? ['Layer ' + (ab.best[1] + 1) + ', head ' + (ab.best[2] + 1) + ' puts ' + fmt.pct(ab.best[0]) + ' on ', T(shown[ab.best[3]]), ', ' + (ab.best[3] - pos) + (ab.best[3] - pos === 1 ? ' token' : ' tokens') + ' after the gap: text a decoder never sees.']
                  : 'Here no head takes much from the tokens after the gap.')),
            el('div', { class: 'bt-card' }, el('h4', { text: 'The decoder of this page' }), el('p', { class: 'muted', text: 'reads only what comes before the gap' }), bars(top(trG.probs[pos - 1], App.vocab), words[pos]), ag.node,
              el('p', { class: 'pp-cap', style: { marginTop: '10px' } }, 'It predicts the hidden token from the one before it. Everything from the gap onwards is out of its sight (hatched).'))),
          el('div', { class: 'hd-explain', style: { marginTop: '16px' }, role: 'status' }, B('The hidden token was “' + words[pos] + '”. '), 'BERT gives it ' + fmt.pct1(pb) + ', the decoder ' + fmt.pct1(pg) + '. ', note));
      } else {
        fates = fates || recipe();
        const shown = words.map((w, i) => (fates.has(i) ? fates.get(i)[1] : w)), tr = TModel.forward(bert, shown.map((w) => bstoi[w]));
        const rows = [...fates.keys()].sort((a, b) => a - b), losses = rows.map((i) => -Math.log(tr.probs[i][bstoi[words[i]]]));
        const cls = { mask: 'masked', swap: 'swapped', keep: 'kept' }, say = (i) => ({ mask: '[MASK]', swap: shown[i] + ' (random)', keep: shown[i] + ' (unchanged)' })[fates.get(i)[0]];
        main.append(
          el('div', { class: 'fig-h', text: 'What BERT is shown. ' + rows.length + ' of the ' + (words.length - 1) + ' tokens after <s> ' + (rows.length === 1 ? 'was' : 'were') + ' chosen. Dashed: replaced by [MASK]. Shaded: a random token. Ringed: left as it is.' }), el('div', { style: { height: '6px' } }),
          el('div', { class: 'bt-row' }, shown.map((w, i) => el('span', { class: 'tok' + (fates.has(i) ? ' ' + cls[fates.get(i)[0]] : ''), text: w }))),
          el('div', { style: { height: '16px' } }),
          el('div', { class: 'scroll-x' }, table({ corner: 'position', cols: ['was', 'is shown as', 'BERT’s best guess', 'p(right token)', 'loss'], rows: rows.map((i) => String(i + 1)),
            cell: (r, j) => { const i = rows[r], best = top(tr.probs[i], BV, 1)[0]; return { text: [words[i], say(i), best[0] + '  ' + fmt.pct(best[1]), num(tr.probs[i][bstoi[words[i]]], 3), num(losses[r], 3)][j], cls: j < 3 ? 'txt' : '' }; } })),
          el('div', { class: 'hd-explain', style: { marginTop: '16px' }, role: 'status' }, B('Loss of this story: ' + num(losses.reduce((a, b) => a + b, 0) / losses.length, 3) + '. '),
            'That is the average of −ln p over the ' + (rows.length === 1 ? 'one chosen position' : rows.length + ' chosen positions') + '. The other ' + (words.length - rows.length) + ' tokens are read but not scored. A token that was left as it is still has to be predicted: the model cannot tell which of the tokens it sees are the ones it is scored on.'));
      }
      if (focusKey) { const b = body.querySelector('[data-pk="' + focusKey + '"]'); if (b) b.focus({ preventScroll: true }); }
    }
    App.bert = { fill(wordsIn, p) { const shown = wordsIn.map((w, i) => (i === p ? '[MASK]' : w)); return TModel.forward(bert, shown.map((w) => bstoi[w])).probs[p]; }, vocab: BV, state: () => ({ mode, pos, words }) };
    draw();
    return null;
  });
})();
