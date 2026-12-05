/* ---------------------------------------------------------------------------
   Section "Before the transformer", first half: the n-gram and the tf-idf
   worksheets. Both follow the pattern of the attention worksheet: steps along
   the top, one table per step, and the sum behind whichever number is pressed.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, clear, $, fmt, figure } = App;
  const C = Classic, sum = C.sum;

  const whole = (x) => Math.abs(x - Math.round(x)) < 1e-9;
  const num = (x, d = 2) => (x === Infinity ? '∞' : whole(x) ? fmt.num(Math.round(x), 0) : fmt.num(x, d));
  const T = (w) => el('span', { class: 'tok', text: w });
  const calc = (label, ...kids) => el('p', { class: 'pp-calc' }, label ? el('span', { class: 'pp-calc-l', text: label }) : null, el('span', null, kids));
  const title = (...kids) => el('div', { class: 'pp-work-h' }, kids);
  const no = (t) => el('i', { class: 'pp-no', lang: 'no', text: t });
  const B = (t) => el('b', { text: t });
  const list = (items) => items.map((x, i) => (i === 0 ? '' : i === items.length - 1 ? ' and ' : ', ') + x).join('');

  /** Steps along the top, an explanation, a place for the table and one for the working. */
  function sheet(body, top, steps, render) {
    let step = 0;
    const stepRow = el('div', { class: 'steps', role: 'group', 'aria-label': 'Step of the calculation' });
    const explain = el('div', { class: 'hd-explain', 'aria-live': 'polite' });
    const eq = el('div', { class: 'pp-eq scroll-x' }), work = el('div', { class: 'pp-work', 'aria-live': 'polite' });
    body.append(top, el('div', { class: 'hd-steps' }, stepRow), explain, el('div', { class: 'pp-main stack' }, eq, work));
    function draw(focusKey) {
      clear(stepRow);
      steps.forEach((s, i) => stepRow.append(el('button', { type: 'button', class: 'step' + (step === i ? ' on' : ''), 'aria-pressed': step === i ? 'true' : 'false', data: { pk: 'step' + i },
        onclick: () => { step = i; draw('step' + i); } }, el('b', { text: i + 1 }), s[0])));
      clear(explain).append(B((step + 1) + '. ' + steps[step][0] + '. '), ...steps[step][1]());
      clear(eq); clear(work);
      const w = render(step, eq) || {};
      work.className = 'pp-work' + (w.fig ? ' has-fig' : '');
      work.append(...[el('div', { class: 'pp-work-a' }, w.a || []), w.fig, w.xl].filter(Boolean));
      if (focusKey) { const b = body.querySelector('[data-pk="' + focusKey + '"]'); if (b) b.focus({ preventScroll: true }); }
    }
    return { draw, step: () => step };
  }
  /** A plain table of numbers whose cells can be pressed. */
  function table(o) {
    const t = el('table', { class: 'ct' + (o.cls ? ' ' + o.cls : '') });
    t.append(el('thead', null, el('tr', null, el('th', { class: 'ct-corner' }, o.corner || ''), o.cols.map((c, j) => el('th', { scope: 'col', class: o.colOn === j ? 'on' : '' }, c)))));
    const tb = el('tbody');
    o.rows.forEach((r, i) => tb.append(el('tr', null, el('th', { scope: 'row', class: o.rowOn === i ? 'on' : '' }, r), o.cols.map((_, j) => {
      const c = o.cell(i, j);
      return el('td', { class: c.cls || '' }, c.pick ? el('button', { type: 'button', class: 'pm-b', data: { pk: c.key }, 'aria-label': c.label, onclick: c.pick, text: c.text }) : el('span', { text: c.text }));
    }))));
    t.append(tb);
    return t;
  }
  const field = (label, control, cls) => el('label', { class: 'cl-field' + (cls ? ' ' + cls : '') }, el('span', { text: label }), control);
  const presetSelect = (presets, onpick) => {
    const s = el('select', { class: 'sel', 'aria-label': 'Example' }, presets.map((p, i) => el('option', { value: String(i), text: p[0] })));
    s.addEventListener('change', () => onpick(Number(s.value)));
    return s;
  };
  App.cl = { sheet, table, num, T, calc, title, no, B, field };

  // ======================================================================
  // n-grams
  // ======================================================================
  const NG = [
    ['Four sentences from the toy language', 'Kari likes milk\nKari likes tea\nOla likes milk\nOla keeps hens', 'Ola likes tea', 2, 2],
    ['The textbook’s three sentences', 'I am Sam\nSam I am\nI do not like green eggs and ham', 'I am Sam', 1, 1],
  ];
  figure('fig-ngram', (root) => {
    const body = $('.fig-body', root);
    let text = NG[0][1], test = NG[0][2], smooth = false, n = 2, si = NG[0][3], sj = NG[0][4];
    const ta = el('textarea', { class: 'cl-ta', rows: '4', spellcheck: 'false' });
    const ti = el('input', { class: 'cl-in', type: 'text', spellcheck: 'false' });
    const sm = el('input', { type: 'checkbox', id: 'ng-smooth' });
    ta.value = text; ti.value = test;
    ta.addEventListener('input', () => { text = ta.value; S.draw(); });
    ti.addEventListener('input', () => { test = ti.value; S.draw(); });
    sm.addEventListener('change', () => { smooth = sm.checked; S.draw(); });
    const top = el('div', { class: 'cl-top' },
      field('Sentences to learn from, one on each line', ta),
      el('div', { class: 'cl-col' }, field('Sentence to score', ti),
        el('div', { class: 'pp-actions' }, el('label', { class: 'pp-check', for: 'ng-smooth' }, sm, 'Add-one smoothing'),
          presetSelect(NG, (i) => { text = ta.value = NG[i][1]; test = ti.value = NG[i][2]; si = NG[i][3]; sj = NG[i][4]; S.draw(); }))));
    const STEPS = [
      ['Cut', () => ['An n-gram is a run of n tokens. Every sentence gets a start mark <s> and an end mark </s>, so the model can also learn how sentences begin and end. Below, each sentence is cut into its ', n === 1 ? 'single tokens' : n === 2 ? 'bigrams' : 'trigrams', '.']],
      ['Count', () => ['Count how often each bigram occurs. A row is the token that comes first, a column the token that follows it. The last column is the row’s total: how often the first token is followed by anything at all.']],
      ['Divide', () => (smooth
        ? ['With add-one smoothing (', no('glatting'), '), 1 is added to every count before dividing, and the size of the vocabulary V to the row’s total, so that the row still adds up to 1. No bigram has probability 0 any more.']
        : ['Divide each count by its row’s total. The result is the probability that the column’s token comes next, given the row’s token. Each row adds up to 1. The model looks one token back and no further: that is the Markov assumption.'])],
      ['Multiply', () => ['The probability of a whole sentence is the product of its bigram probabilities, </s> included. Perplexity (', no('perpleksitet'), ') turns that into a number that does not depend on the length: the probability to the power of −1 ∕ N, where N is the number of tokens predicted. Lower is better.']],
    ];
    const S = sheet(body, top, STEPS, (step, eq) => {
      const sents = C.sentences(text).slice(0, 12);
      if (!sents.length) { eq.append(el('p', { class: 'muted', text: 'Write at least one sentence above.' })); return {}; }
      const m = C.bigrams(sents), k = smooth ? 1 : 0, a = [];
      si = Math.min(si, m.prevs.length - 1); sj = Math.min(sj, m.nexts.length - 1);
      const prev = m.prevs[si], next = m.nexts[sj];
      let xl = null;
      if (step === 0) {
        const seg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Length of the n-grams' }, [1, 2, 3].map((v) => el('button', { type: 'button', 'aria-pressed': n === v ? 'true' : 'false', data: { pk: 'n' + v },
          onclick: () => { n = v; S.draw('n' + v); }, text: v === 1 ? 'n = 1, unigrams' : v === 2 ? 'n = 2, bigrams' : 'n = 3, trigrams' })));
        const counts = new Map();
        sents.forEach((s) => C.ngrams(s, n).forEach((g) => counts.set(g.join(' '), (counts.get(g.join(' ')) || 0) + 1)));
        eq.append(seg, el('div', { class: 'ng-list' }, sents.map((s, i) => el('div', { class: 'ng-row' }, el('span', { class: 'ng-n', text: String(i + 1) }), C.ngrams(s, n).map((g) => el('span', { class: 'ng', text: g.join(' ') }))))));
        const sorted = [...counts].sort((x, y) => y[1] - x[1]);
        a.push(title('What was cut'), el('p', null, B(String(sum(sorted.map((x) => x[1])))), ' ' + (n === 1 ? 'tokens' : n === 2 ? 'bigrams' : 'trigrams') + ' in all, ', B(String(sorted.length)), ' different ones. The most frequent:'),
          el('div', { class: 'ng-top' }, sorted.slice(0, 8).map(([g, c]) => el('span', { class: 'ng' }, g, el('b', { text: ' ×' + c })))),
          el('p', { class: 'muted', text: n === 1 ? 'A unigram model ignores what came before. It only knows how common each token is.' : n === 2 ? 'A sentence of m words gives m + 1 bigrams, because of the two marks.' : 'A trigram model looks two tokens back. It needs far more text, because most trigrams are seen rarely or never.' }));
      } else if (step === 1 || step === 2) {
        const prob = step === 2;
        eq.append(table({ corner: 'first ↓  next →', cols: m.nexts.concat([prob ? 'sum' : 'total']), rows: m.prevs.map((w) => T(w)), rowOn: si, colOn: sj,
          cell: (i, j) => {
            if (j === m.nexts.length) return { text: prob ? num(sum(m.nexts.map((w) => C.pBigram(m, m.prevs[i], w, k)))) : num(m.C(m.prevs[i])), cls: 'tot' };
            const c = m.c(m.prevs[i], m.nexts[j]), v = prob ? C.pBigram(m, m.prevs[i], m.nexts[j], k) : c;
            return { text: num(v), cls: (v === 0 ? 'zero ' : '') + (i === si && j === sj ? 'sel' : ''), key: 'c' + i + '_' + j, pick: () => { si = i; sj = j; S.draw('c' + i + '_' + j); },
              label: m.prevs[i] + ' followed by ' + m.nexts[j] + ': ' + num(v) };
          } }));
        const c = m.c(prev, next), Ctot = m.C(prev);
        if (!prob) {
          const where = sents.map((s, i) => (['<s>', ...s, '</s>'].some((w, q, seq) => w === prev && seq[q + 1] === next) ? i + 1 : 0)).filter(Boolean);
          a.push(title('“', prev, ' ', next, '”'), el('p', null, 'Occurs ', B(String(c)), c === 1 ? ' time' : ' times', where.length ? ', in ' + (where.length === 1 ? 'sentence ' : 'sentences ') + list(where) + '.' : '.'),
            el('p', null, T(prev), ' is followed by something ', B(String(Ctot)), Ctot === 1 ? ' time' : ' times', ' in all. That is the total of its row, and the number the next step divides by.'));
        } else if (!smooth) {
          a.push(title('P( ', next, ' | ', prev, ' )'), el('p', null, 'How often ', T(prev), ' is followed by ', T(next), ', out of all the times ', T(prev), ' is followed by anything.'),
            calc(null, 'count(' + prev + ' ' + next + ') ∕ count(' + prev + ') = ' + c + ' ∕ ' + Ctot + ' = ', B(num(C.pBigram(m, prev, next)))),
            c === 0 ? el('p', { class: 'muted', text: 'Never seen, so the probability is 0, and any sentence that contains this bigram gets probability 0 as well. Smoothing is the cure.' }) : null);
        } else {
          a.push(title('P( ', next, ' | ', prev, ' ) with add-one'), el('p', null, 'V is the number of different tokens that can come next: ', B(String(m.V)), ' here, the ' + (m.V - 1) + ' words and </s>.'),
            calc(null, '(count + 1) ∕ (total + V) = (' + c + ' + 1) ∕ (' + Ctot + ' + ' + m.V + ') = ', B(num(C.pBigram(m, prev, next, 1), 3))),
            el('p', { class: 'muted' }, 'Without smoothing it was ' + num(C.pBigram(m, prev, next)) + '. Smoothing takes probability from what was seen and hands it to what was not. With so little text it takes a great deal.'));
          xl = App.excelBox('=(' + c + '+1)/(' + Ctot + '+' + m.V + ')', '=(' + c + '+1)/(' + Ctot + '+' + m.V + ')');
        }
      } else {
        const toks = C.words(test);
        if (!toks.length) { eq.append(el('p', { class: 'muted', text: 'Write a sentence to score above.' })); return {}; }
        const r = C.sentenceProb(m, toks, k);
        eq.append(table({ corner: '', cols: k ? ['count + 1', 'row total + V', 'probability'] : ['count', 'row total', 'probability'], rows: r.steps.map((s) => el('span', null, T(s.prev), ' → ', T(s.next))),
          cell: (i, j) => ({ text: j === 0 ? num(r.steps[i].c) + (k ? ' + 1' : '') : j === 1 ? num(r.steps[i].C) + (k ? ' + ' + m.V : '') : num(r.steps[i].p, 3), cls: j === 2 && r.steps[i].p === 0 ? 'zero sel' : j === 2 ? 'strongcol' : '' }) }));
        const unknown = r.steps.filter((s) => !s.known).map((s) => s.next);
        a.push(title('“', toks.join(' '), '”'),
          calc('probability', r.steps.map((s) => num(s.p, 3)).join(' · ') + ' = ', B(r.p === 0 ? '0' : r.p < 0.001 ? r.p.toExponential(2).replace('e-', ' × 10^−') : num(r.p, 4))),
          calc('perplexity', r.p > 0 ? ['N = ' + r.N + ' tokens are predicted (' + (r.N - 1) + (r.N === 2 ? ' word' : ' words') + ' and </s>):  P^(−1∕' + r.N + ') = ', B(num(r.pp))] : [B('∞'), ', because the probability is 0']),
          unknown.length ? el('p', { class: 'muted' }, 'The model has never seen ' + list(unknown.map((w) => '“' + w + '”')) + ' at all. A real model would map such words to a token for unknown words.')
            : r.p === 0 ? el('p', { class: 'muted', text: 'One bigram was never seen, so the whole product is 0. Tick “Add-one smoothing” and look again.' })
              : el('p', { class: 'muted' }, 'A perplexity of ' + num(r.pp) + ' says the model was, on average, as unsure as if it had to choose between ' + num(r.pp) + ' equally likely tokens at every step.'));
        if (r.p > 0) xl = App.excelBox('=' + r.steps.map((s) => String(+s.p.toFixed(4))).join('*'), '=' + r.steps.map((s) => String(+s.p.toFixed(4)).replace('.', ',')).join('*'),
          ['Then the perplexity: ', el('code', { html: '=<i>P</i>^(-1/' + r.N + ')' }), '. Long sentences are safer with logarithms: add up ', el('code', { html: 'LN(<i>p</i>)' }), ' for each step instead of multiplying.']);
      }
      return { a, xl };
    });
    S.draw();
    return null;
  });

  // ======================================================================
  // tf-idf
  // ======================================================================
  const TF = [
    ['Four notes about people', ['Kari likes milk and Kari orders milk', 'Kari keeps goats and hens', 'Ola likes juice and Ola keeps hens', 'Emil likes water and tea'], 'Kari keeps'],
    ['The textbook’s example', ['Sweet sweet nurse! Love?', 'Sweet sorrow', 'How sweet is love?', 'Nurse!'], 'sweet love'],
  ];
  figure('fig-tfidf', (root) => {
    const body = $('.fig-body', root);
    let docs = TF[0][1].slice(), query = TF[0][2], mode = 'log', si = 0, sj = 0;
    const inputs = docs.map((d, i) => { const x = el('input', { class: 'cl-in', type: 'text', spellcheck: 'false' }); x.value = d; x.addEventListener('input', () => { docs[i] = x.value; S.draw(); }); return x; });
    const qi = el('input', { class: 'cl-in', type: 'text', spellcheck: 'false' });
    qi.value = query;
    qi.addEventListener('input', () => { query = qi.value; S.draw(); });
    const modeSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'How tf is defined' });
    const top = el('div', { class: 'cl-top' },
      el('div', { class: 'cl-col' }, el('div', { class: 'fig-h', text: 'Documents' }), inputs.map((x, i) => { x.setAttribute('aria-label', 'Document d' + (i + 1)); return field('d' + (i + 1), x, 'inline'); })),
      el('div', { class: 'cl-col' }, field('Query q', qi), el('div', { class: 'cl-field' }, el('span', { text: 'tf is' }), modeSeg),
        el('div', { class: 'pp-actions' }, presetSelect(TF, (i) => { docs = TF[i][1].slice(); inputs.forEach((x, n) => { x.value = docs[n]; }); query = qi.value = TF[i][2]; si = sj = 0; S.draw(); }))));
    const STEPS = [
      ['Count', () => ['Count how often each term occurs in each document. Letters are made lower case and punctuation is dropped. Word order is thrown away: a document is now a column of counts, and so is the query.']],
      ['tf', () => (mode === 'log'
        ? ['Term frequency (', no('termfrekvens'), '). The textbook dampens the count: tf = 1 + log', el('sub', { text: '10' }), ' of the count, and 0 if the term does not occur. Ten occurrences then weigh twice as much as one, not ten times as much.']
        : ['Term frequency (', no('termfrekvens'), '). Here tf is simply the count. Many courses use this, the simplest version.'])],
      ['idf', () => ['Inverse document frequency (', no('invers dokumentfrekvens'), '). df is the number of documents a term occurs in, and idf = log', el('sub', { text: '10' }), '(N ∕ df), with N the number of documents. A rare term gets a high idf. A term that is in every document gets 0: it cannot tell the documents apart.']],
      ['Multiply', () => ['The weight of a term in a document is tf × idf. A term weighs a lot when it is frequent in this document and rare in the others.']],
      ['Compare', () => ['Each document is now a vector, and so is the query. Their cosine similarity (', no('cosinuslikhet'), ') is the dot product divided by both lengths. It is 1 when the vectors point the same way and 0 when they share no term. The documents are ranked by it.']],
    ];
    const S = sheet(body, top, STEPS, (step, eq) => {
      clear(modeSeg).append(...[['log', '1 + log₁₀ of the count'], ['raw', 'the count itself']].map(([v, t]) => el('button', { type: 'button', 'aria-pressed': mode === v ? 'true' : 'false', data: { pk: 'tf' + v }, onclick: () => { mode = v; S.draw('tf' + v); }, text: t })));
      const D = docs.map(C.terms), r = C.tfidf(D, C.terms(query), mode), a = [];
      if (!r.vocab.length) { eq.append(el('p', { class: 'muted', text: 'Write something in the documents above.' })); return {}; }
      si = Math.min(si, r.vocab.length - 1);
      const cols = docs.map((_, j) => 'd' + (j + 1)).concat(['q']), nd = docs.length, term = r.vocab[si];
      const at = (M, q, i, j) => (j === nd ? q[i] : M[i][j]);
      let xl = null;
      const pick = (i, j, cap) => () => { si = i; sj = Math.min(j, cap); S.draw('c' + i + '_' + j); };
      if (step === 0 || step === 1 || step === 3) {
        const M = step === 0 ? r.count : step === 1 ? r.tf : r.w, Q = step === 0 ? r.qcount : step === 1 ? r.qtf : r.qw;
        sj = Math.min(sj, nd);
        eq.append(table({ corner: 'term', cols, rows: r.vocab.map((t) => T(t)), rowOn: si, colOn: sj,
          cell: (i, j) => { const v = at(M, Q, i, j); return { text: num(v, 3), cls: (v === 0 ? 'zero ' : '') + (j === nd ? 'qcol ' : '') + (i === si && j === sj ? 'sel' : ''), key: 'c' + i + '_' + j, pick: pick(i, j, nd), label: r.vocab[i] + ' in ' + cols[j] + ': ' + num(v, 3) }; } }));
        const cnt = at(r.count, r.qcount, si, sj), tf = at(r.tf, r.qtf, si, sj), where = sj === nd ? 'the query' : 'd' + (sj + 1);
        if (step === 0) a.push(title(T(term), ' in ' + where), el('p', null, 'Occurs ', B(String(cnt)), cnt === 1 ? ' time.' : ' times.'),
          r.unknown.length ? el('p', { class: 'muted' }, 'The query word' + (r.unknown.length > 1 ? 's ' : ' ') + list(r.unknown.map((w) => '“' + w + '”')) + (r.unknown.length > 1 ? ' are' : ' is') + ' in none of the documents and cannot match anything.') : null);
        else if (step === 1) {
          a.push(title('tf of ', T(term), ' in ' + where), cnt === 0 ? el('p', null, 'The term does not occur, so tf = ', B('0'), '.')
            : mode === 'log' ? calc(null, '1 + log₁₀(' + cnt + ') = 1 + ' + num(Math.log10(cnt), 3) + ' = ', B(num(tf, 3))) : el('p', null, 'The count itself: ', B(num(tf)), '.'));
          if (cnt > 0 && mode === 'log') xl = App.excelBox('=1+LOG10(' + cnt + ')', '=1+LOG10(' + cnt + ')');
        } else {
          a.push(title('Weight of ', T(term), ' in ' + where), calc(null, 'tf × idf = ' + num(tf, 3) + ' × ' + num(r.idf[si], 3) + ' = ', B(num(tf * r.idf[si], 3))),
            r.idf[si] === 0 ? el('p', { class: 'muted' }, 'The term is in every document, so its weight is 0 everywhere, however often it occurs.') : null);
        }
      } else if (step === 2) {
        eq.append(table({ corner: 'term', cols: ['df', 'N ∕ df', 'idf'], rows: r.vocab.map((t) => T(t)), rowOn: si,
          cell: (i, j) => ({ text: j === 0 ? num(r.df[i]) : j === 1 ? num(r.N / r.df[i]) : num(r.idf[i], 3), cls: (j === 2 && r.idf[i] === 0 ? 'zero ' : '') + (i === si && j === 2 ? 'sel' : ''), key: 'c' + i + '_' + j, pick: () => { si = i; S.draw('c' + i + '_' + j); }, label: r.vocab[i] + ': ' + ['df ', 'N over df ', 'idf '][j] + num(j === 0 ? r.df[i] : j === 1 ? r.N / r.df[i] : r.idf[i], 3) }) }));
        a.push(title('idf of ', T(term)), el('p', null, 'It occurs in ', B(String(r.df[si])), ' of the ', B(String(r.N)), ' documents.'),
          calc(null, 'log₁₀(' + r.N + ' ∕ ' + r.df[si] + ') = log₁₀(' + num(r.N / r.df[si]) + ') = ', B(num(r.idf[si], 3))),
          el('p', { class: 'muted', text: 'The query is not counted as a document. It borrows the idf of the collection.' }));
        xl = App.excelBox('=LOG10(' + r.N + '/' + r.df[si] + ')', '=LOG10(' + r.N + '/' + r.df[si] + ')');
      } else {
        sj = Math.min(sj, nd - 1);
        const lq = r.len(r.qw), best = Math.max(...r.cos), dots = docs.map((_, j) => C.dot(r.qw, r.col(j)));
        eq.append(table({ corner: el('span', { class: 'ct-long', text: 'document' }), cols: ['q · d', 'length of d', 'cosine', ''], rows: docs.map((d, j) => el('span', null, B('d' + (j + 1) + ' '), el('span', { class: 'muted ct-long', text: d.length > 34 ? d.slice(0, 32) + '…' : d }))), rowOn: sj,
          cell: (i, j) => (j === 3 ? { text: r.cos[i] > 0 && r.cos[i] === best ? 'best match' : '', cls: 'tag' }
            : { text: num(j === 0 ? dots[i] : j === 1 ? r.len(r.col(i)) : r.cos[i], 3), cls: (j === 2 && r.cos[i] === 0 ? 'zero ' : '') + (i === sj && j === 2 ? 'sel' : ''), key: 'd' + i + '_' + j, pick: () => { sj = i; S.draw('d' + i + '_' + j); }, label: 'd' + (i + 1) + ', ' + ['dot product', 'length', 'cosine'][j] }) }));
        const d = r.col(sj), shared = r.vocab.map((t, i) => i).filter((i) => r.qw[i] !== 0 && d[i] !== 0);
        a.push(title('The query against d' + (sj + 1)),
          shared.length ? calc('dot product, over the terms they share (' + list(shared.map((i) => r.vocab[i])) + ')', shared.map((i) => num(r.qw[i], 3) + '·' + num(d[i], 3)).join(' + ') + ' = ', B(num(dots[sj], 3)))
            : el('p', null, 'They share no term that carries weight, so the dot product is ', B('0'), '.'),
          calc('lengths', '|q| = ' + num(lq, 3) + '   |d' + (sj + 1) + '| = ' + num(r.len(d), 3) + '   (square every weight, add up, take the root)'),
          lq && r.len(d) ? calc('cosine', num(dots[sj], 3) + ' ∕ (' + num(lq, 3) + ' · ' + num(r.len(d), 3) + ') = ', B(num(r.cos[sj], 3))) : null,
          el('p', { class: 'muted', text: 'Dividing by the lengths keeps a long document from winning just because it has more words.' }));
        xl = App.excelBox('=SUMPRODUCT(<i>q</i>, <i>d</i>)/SQRT(SUMPRODUCT(<i>q</i>, <i>q</i>)*SUMPRODUCT(<i>d</i>, <i>d</i>))', '=SUMMERPRODUKT(<i>q</i>; <i>d</i>)/ROT(SUMMERPRODUKT(<i>q</i>; <i>q</i>)*SUMMERPRODUKT(<i>d</i>; <i>d</i>))');
      }
      return { a, xl };
    });
    S.draw();
    return null;
  });
})();
