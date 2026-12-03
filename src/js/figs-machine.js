/* ---------------------------------------------------------------------------
   Figure 6: the whole model as one picture. One column per token; attention
   draws lines between columns, the MLP sits on each column, and the read-out
   at the bottom predicts the next token.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, tip, tipShow, tipHide, tipRows, vocab, S, set, figure, CFG } = App;

  /** Strongest reading of j by i over the heads of a layer that are switched on. */
  function edges(ctx, l) {
    const { tr, T } = ctx, H = ctx.model.H;
    const w = [], who = [];
    for (let i = 0; i < T; i++) {
      const wr = new Float64Array(T), hr = new Int8Array(T);
      for (let j = 0; j <= i; j++) {
        let best = 0, bh = -1;
        for (let h = 0; h < H; h++) {
          if (ctx.S.off.has('h' + l + '.' + h)) continue;
          const at = ctx.S.offAt[l + '.' + h];
          if (at && at.includes(i)) continue;
          const a = tr.layers[l].att[h][i][j];
          if (a > best) { best = a; bh = h; }
        }
        wr[j] = best; hr[j] = bh;
      }
      w.push(wr); who.push(hr);
    }
    return { w, who };
  }
  App.edges = edges;

  figure('fig-machine', (root) => {
    const body = $('.fig-body', root);
    const scroller = el('div', { class: 'scroll-x' });
    const foot = el('div', { class: 'mach-foot' },
      el('div', { class: 'legend' },
        el('span', null, el('i', { class: 'line', style: { background: 'var(--ink)' } }), 'reads a lot'),
        el('span', null, el('i', { class: 'line', style: { background: 'var(--ink)', opacity: 0.25 } }), 'reads a little'),
        el('span', null, el('i', { style: { background: 'var(--q)', borderRadius: '50%' } }), 'the column you picked')),
      el('span', { class: 'muted', text: 'Pick any token in the top row.' }));
    body.append(scroller, foot);
    let lastW = 0;
    const ro = new ResizeObserver(() => { const w = scroller.clientWidth; if (Math.abs(w - lastW) > 4 && App.ctx) { lastW = w; draw(App.ctx); } });
    ro.observe(scroller);

    function draw(ctx) {
      const { tr, T, pos, words, model } = ctx;
      const L = model.L;
      const avail = scroller.clientWidth || 990;
      lastW = avail;
      const leftW = 112, rightW = 182;
      const colW = Math.max(46, Math.min(66, (avail - leftW - rightW) / T));
      const W = Math.round(leftW + T * colW + rightW);
      const X = (t) => leftW + (t + 0.5) * colW;
      const yTok = 18, yEmb = 52, bandH = 82, mlpGap = 46;
      const yAttTop = [], yAttBot = [], yMlp = [];
      let y = yEmb;
      for (let l = 0; l < L; l++) { yAttTop.push(y); y += bandH; yAttBot.push(y); y += mlpGap; yMlp.push(y); }
      const yOut = y + 40;
      const Hh = yOut + 26;
      const svg = sv('svg', { class: 'mach', width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, role: 'group', 'aria-label': 'The model, one column per token' });

      // bands behind the attention steps, and left-hand labels
      for (let l = 0; l < L; l++) {
        svg.append(sv('rect', { class: 'band', x: leftW - 4, y: yAttTop[l] + 8, width: T * colW + 8, height: bandH - 16, rx: 8 }));
        svg.append(sv('text', { class: 'lab-b', x: 0, y: (yAttTop[l] + yAttBot[l]) / 2 - 3, text: 'Attention' }),
          sv('text', { x: 0, y: (yAttTop[l] + yAttBot[l]) / 2 + 13, text: 'layer ' + (l + 1) }),
          sv('text', { class: 'lab-b', x: 0, y: yAttBot[l] + mlpGap / 2 - 3, text: 'MLP' }),
          sv('text', { x: 0, y: yAttBot[l] + mlpGap / 2 + 13, text: 'layer ' + (l + 1) }));
      }
      svg.append(sv('text', { class: 'lab-b', x: 0, y: yEmb + 4, text: 'Embedding' }),
        sv('text', { class: 'lab-b', x: 0, y: yOut - 2, text: 'Predicts' }), sv('text', { x: 0, y: yOut + 14, text: 'next token' }));

      // which tokens does the picked column read in the last layer? their own inputs get emphasis too
      const E = [];
      for (let l = 0; l < L; l++) E.push(edges(ctx, l));
      const via = new Float64Array(T);           // how much the reader draws on column j in layer 2+
      for (let l = 1; l < L; l++) for (let j = 0; j <= pos; j++) via[j] = Math.max(via[j], E[l].w[pos][j]);

      const gFaint = sv('g'), gPath = sv('g'), gFocus = sv('g'), gHit = sv('g');
      for (let l = 0; l < L; l++) {
        const y1 = yAttTop[l] + 5, y2 = yAttBot[l] - 5, ym = (y1 + y2) / 2;
        for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) {
          const w = E[l].w[i][j];
          if (w < 0.05) continue;
          const d = i === j ? `M${X(i)} ${y1}L${X(i)} ${y2}` : `M${X(j)} ${y1}C${X(j)} ${ym} ${X(i)} ${ym} ${X(i)} ${y2}`;
          const focus = i === pos;
          const hop = !focus && l === 0 && L > 1 && via[i] > 0.15 && i !== pos;
          const attrs = { class: 'edge', d };
          if (focus) {
            attrs['stroke-width'] = (1 + 3.2 * w).toFixed(2); attrs.opacity = (0.18 + 0.82 * w).toFixed(3);
            gFocus.append(sv('path', attrs));
          } else if (hop) {
            const k = Math.min(1, via[i] * 1.4);
            attrs['stroke-width'] = (0.8 + 2.6 * w).toFixed(2); attrs.opacity = ((0.12 + 0.7 * w) * k).toFixed(3);
            gPath.append(sv('path', attrs));
          } else {
            attrs['stroke-width'] = (0.6 + 1.2 * w).toFixed(2); attrs.opacity = (0.03 + 0.13 * w).toFixed(3);
            gFaint.append(sv('path', attrs));
          }
          if (focus || hop) {
            const hit = sv('path', { class: 'hit', d });
            const head = E[l].who[i][j];
            const say = () => tipRows(fmt.pct(w), '“' + words[i] + '” reads “' + words[j] + '”' + (i === j ? ' (itself)' : ''),
              'layer ' + (l + 1) + ', head ' + (l + 1) + '.' + (head + 1));
            hit.addEventListener('pointerenter', (e) => tipShow(hit, say, e));
            hit.addEventListener('pointermove', (e) => tipShow(hit, say, e));
            hit.addEventListener('pointerleave', tipHide);
            gHit.append(hit);
          }
        }
      }
      svg.append(gFaint, gPath);

      // streams, nodes, MLP boxes
      const gCols = sv('g');
      for (let t = 0; t < T; t++) {
        const r = t === pos ? ' reader' : '';
        gCols.append(sv('line', { class: 'stream' + r, x1: X(t), x2: X(t), y1: yTok + 13, y2: yEmb }));
        for (let l = 0; l < L; l++) gCols.append(sv('line', { class: 'stream' + r, x1: X(t), x2: X(t), y1: yAttBot[l], y2: yMlp[l] }));
        gCols.append(sv('line', { class: 'stream' + r, x1: X(t), x2: X(t), y1: yMlp[L - 1], y2: yOut - 16 }));
      }
      svg.append(gCols, gFocus);
      const gNodes = sv('g');
      for (let t = 0; t < T; t++) {
        const r = t === pos ? ' reader' : '';
        gNodes.append(sv('circle', { class: 'node' + r, cx: X(t), cy: yEmb, r: 4.5 }));
        for (let l = 0; l < L; l++) {
          gNodes.append(sv('circle', { class: 'node' + r, cx: X(t), cy: yAttBot[l], r: 4.5 }));
          const off = ctx.S.off.has('m' + l);
          gNodes.append(sv('rect', { class: 'mlp' + r + (off ? ' off' : ''), x: X(t) - 7, y: yAttBot[l] + mlpGap / 2 - 7, width: 14, height: 14, rx: 3 }));
          gNodes.append(sv('circle', { class: 'node' + r, cx: X(t), cy: yMlp[l], r: 4.5 }));
        }
      }
      svg.append(gNodes, gHit);

      // token labels (buttons) and per-column predictions
      for (let t = 0; t < T; t++) {
        const w = words[t];
        const tw = Math.min(colW - 6, w.length * 7.3 + 12);
        const g = sv('g', { class: 'tk' + (t === pos ? ' reader' : '') + (w[0] === '<' ? ' special' : ''), tabindex: 0, role: 'button',
          'aria-label': w + ', token ' + (t + 1) + (t === pos ? ', picked' : ''), 'aria-pressed': t === pos ? 'true' : 'false', data: { fk: 'mach' + t } });
        g.append(sv('rect', { x: X(t) - tw / 2, y: yTok - 12, width: tw, height: 24, rx: 6 }),
          sv('text', { x: X(t), y: yTok + 4, 'text-anchor': 'middle', text: w }));
        g.addEventListener('click', () => set({ pos: t }));
        g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); set({ pos: t }); } });
        svg.append(g);
        const p = tr.probs[t]; let top = 0;
        for (let v = 1; v < p.length; v++) if (p[v] > p[top]) top = v;
        const pg = sv('g', { class: 'pred' + (t === pos ? ' reader' : '') });
        pg.append(sv('text', { x: X(t), y: yOut, 'text-anchor': 'middle', text: vocab[top] }),
          sv('text', { class: 'pp', x: X(t), y: yOut + 14, 'text-anchor': 'middle', text: fmt.pct(p[top]) }));
        svg.append(pg);
      }

      // the "if it stopped here" read-out for the picked column
      const lx = leftW + T * colW + 18;
      const lens = sv('g', { class: 'lens' });
      lens.append(sv('text', { x: lx, y: 14, text: 'Stopping here,' }), sv('text', { x: lx, y: 29, text: '“' + words[pos] + '” would predict' }));
      const rows = [[yEmb, tr.stages[0].x[pos]]];
      for (let l = 0; l < L; l++) { rows.push([yAttBot[l], tr.stages[1 + 2 * l].x[pos]]); rows.push([yMlp[l], tr.stages[2 + 2 * l].x[pos]]); }
      for (const [yy, x] of rows) {
        const pr = TModel.lens(model, x).probs; let top = 0;
        for (let v = 1; v < pr.length; v++) if (pr[v] > pr[top]) top = v;
        lens.append(sv('line', { class: 'guide', x1: X(T - 1) + 8, x2: lx - 6, y1: yy, y2: yy }),
          sv('text', { class: 'lw', x: lx, y: yy + 4, text: vocab[top] }),
          sv('rect', { class: 'lt', x: lx + 56, y: yy - 4, width: 50, height: 7, rx: 3 }),
          sv('rect', { class: 'lb', x: lx + 56, y: yy - 4, width: Math.max(1, 50 * pr[top]), height: 7, rx: 3 }),
          sv('text', { class: 'lp', x: lx + 112, y: yy + 4, text: fmt.pct(pr[top]) }));
      }
      svg.append(lens);
      const first = !scroller.firstChild;
      const sl = scroller.scrollLeft;
      clear(scroller).append(svg);
      // on a narrow screen, start at the right-hand end: that is where the picked column and the read-out are
      scroller.scrollLeft = first ? scroller.scrollWidth : sl;
    }
    return draw;
  });

  // buttons in the running text that load an example
  document.addEventListener('click', (e) => {
    const b = e.target.closest('[data-preset]');
    if (b) { App.set({ off: new Set(), offAt: {}, ckpt: App.LAST }); App.setPrompt(App.PRESETS[+b.dataset.preset][1]); }
  });
})();
