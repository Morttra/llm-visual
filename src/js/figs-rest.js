/* ---------------------------------------------------------------------------
   Sections 7 to 12: the MLP, the residual stream, the read-out and sampling,
   story writing, training, attention masks, and the retrieval comparison.
--------------------------------------------------------------------------- */
(() => {
  'use strict';
  const { el, sv, clear, $, fmt, tip, tipShow, tipHide, tipRows, vocab, stoi, S, set, figure, tok, vec, CFG, PACK } = App;
  const L = CFG.n_layer, H = CFG.n_head;

  /** The k likeliest tokens of a distribution, as small labelled bars. */
  function topBars(p, k = 3, marks) {
    const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, k);
    return el('div', { class: 'tb' }, order.map((id) => el('div', { class: 'tb-row' }, tok(id),
      el('span', { class: 'meter' }, el('i', { style: { width: (p[id] * 100) + '%' } })), el('span', { class: 'num', text: fmt.pct(p[id]) }))));
  }
  App.topBars = topBars;

  function readerRow(ctx, prefix, onPick) {
    return ctx.words.map((w, i) => tok(w, { button: true, fk: prefix + i, cls: i === ctx.pos ? 'reader' : '', onclick: () => (onPick ? onPick(i) : set({ pos: i })) }));
  }

  // ------------------------------------------------------ Figure 11: the MLP
  figure('fig-mlp', (root) => {
    const body = $('.fig-body', root);
    let layer = L - 1;
    const seg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Which MLP' });
    const row = el('div', { class: 'tokrow' });
    const flow = el('div', { class: 'mlp-flow' });
    const side = el('div', { class: 'mlp-side' });
    body.append(el('div', { class: 'hd-top' },
      el('div', null, el('div', { class: 'fig-h', text: 'Column' }), el('div', { style: { height: '6px' } }), row),
      el('div', null, el('div', { class: 'fig-h', text: 'Layer' }), el('div', { style: { height: '6px' } }), seg)),
      el('div', { class: 'mlp' }, el('div', { class: 'scroll-x' }, flow), side));
    const gelu = TModel.gelu;
    return (ctx) => {
      const { tr, pos, words, model } = ctx;
      clear(row).append(...readerRow(ctx, 'mlpr'));
      clear(seg);
      for (let a = 0; a < L; a++) seg.append(el('button', { type: 'button', 'aria-pressed': a === layer ? 'true' : 'false', data: { fk: 'mlpl' + a }, text: 'MLP ' + (a + 1), onclick: () => { layer = a; set({}); } }));
      const ly = tr.layers[layer];
      const xin = ly.ln2[pos], pre = ly.mlpPre[pos], act = ly.mlpAct[pos], out = ly.mlpOut[pos];
      const mid = App.robustMax([pre]);
      let on = 0; for (const a of act) if (a > 0.5) on++;
      const off = ctx.S.off.has('m' + layer);
      const lab = (n, t, sub) => el('div', { class: 'mlp-lab' }, el('b', { text: n }), el('span', null, t, sub ? el('small', { text: sub }) : null));
      clear(flow).append(
        lab('1', 'The column’s vector, as the MLP reads it', ' ' + model.D + ' numbers'),
        vec(xin, { bw: 5, gap: 2, h: 34, name: 'input of the MLP' }),
        lab('2', 'Multiplied up by a learned table', ' ' + model.Dm + ' numbers, one per neuron'),
        vec(pre, { bw: 3, gap: 1, h: 40, max: mid, name: 'neuron before the curve' }),
        lab('3', 'Through the curve: negative numbers are flattened', ' ' + on + ' of ' + model.Dm + ' neurons are clearly on'),
        vec(act, { bw: 3, gap: 1, h: 40, max: mid, name: 'neuron after the curve' }),
        lab('4', 'Multiplied back down, and added to the stream', off ? ' switched off: thrown away' : ' ' + model.D + ' numbers'),
        vec(out, { bw: 5, gap: 2, h: 34, name: 'what the MLP adds to the stream' }));
      // the curve, with this column's neurons on it
      const W = 250, Hh = 150, x0 = -4, x1 = 4, y0 = -0.6, y1 = 4;
      const X = (v) => 30 + ((v - x0) / (x1 - x0)) * (W - 40), Y = (v) => Hh - 22 - ((v - y0) / (y1 - y0)) * (Hh - 34);
      const svg = sv('svg', { class: 'gelu', viewBox: `0 0 ${W} ${Hh}`, width: '100%', role: 'img', 'aria-label': 'The curve each neuron passes through' });
      svg.append(sv('line', { class: 'ax', x1: X(x0), x2: X(x1), y1: Y(0), y2: Y(0) }), sv('line', { class: 'ax', x1: X(0), x2: X(0), y1: Y(y0), y2: Y(y1) }));
      let d = '';
      for (let i = 0; i <= 80; i++) { const v = x0 + (i / 80) * (x1 - x0); d += (i ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(gelu(v)).toFixed(1); }
      svg.append(sv('path', { class: 'curve', d }));
      for (const p of pre) { const v = Math.max(x0, Math.min(x1, p)); svg.append(sv('circle', { class: 'nd', cx: X(v), cy: Y(gelu(v)), r: 2.2 })); }
      svg.append(sv('text', { x: X(x1), y: Y(0) + 14, 'text-anchor': 'end', text: 'number going in' }), sv('text', { x: X(0) + 6, y: 12, text: 'number coming out' }),
        sv('text', { x: X(-2), y: Y(0) - 6, 'text-anchor': 'middle', text: 'flattened' }), sv('text', { x: X(2.6) - 8, y: Y(2.6) + 4, 'text-anchor': 'end', text: 'passes' }));
      clear(side).append(
        el('div', null, el('div', { class: 'fig-h', text: 'The curve (GELU), with this column’s ' + model.Dm + ' neurons as dots' }), svg),
        el('div', null, el('div', { class: 'fig-h' }, 'Stopping just before this MLP, ', el('span', { class: 'mono', text: words[pos] }), ' would predict'), el('div', { style: { height: '6px' } }), topBars(TModel.lens(model, ly.xmid[pos]).probs)),
        el('div', null, el('div', { class: 'fig-h', text: 'Just after it' }), el('div', { style: { height: '6px' } }), topBars(TModel.lens(model, ly.xout[pos]).probs)));
    };
  });

  // --------------------------------------------- Figure 12: the residual stream
  figure('fig-stream', (root) => {
    const body = $('.fig-body', root);
    const row = el('div', { class: 'tokrow' });
    const table = el('div', { class: 'st scroll-x' });
    const ln = el('div', { class: 'st-ln' });
    body.append(el('div', { class: 'fig-h', text: 'Column' }), el('div', { style: { height: '6px' } }), row, table, ln);
    return (ctx) => {
      const { tr, pos, words, model } = ctx;
      clear(row).append(...readerRow(ctx, 'str'));
      const stages = tr.stages;
      const add = [tr.x0[pos]];
      for (let l = 0; l < L; l++) { add.push(tr.layers[l].attnOut[pos]); add.push(tr.layers[l].mlpOut[pos]); }
      const smax = App.robustMax(stages.map((s) => s.x[pos]));
      const amax = App.robustMax(add);
      const names = ['Embedding'];
      for (let l = 0; l < L; l++) { names.push('Attention ' + (l + 1)); names.push('MLP ' + (l + 1)); }
      const g = el('div', { class: 'st-grid' });
      g.append(el('div', { class: 'st-h' }, el('span', { text: 'step' }), el('span', { text: 'what it adds' }), el('span'), el('span', { text: 'the stream after it' }), el('span', { text: 'stopping here, the column would predict' })));
      stages.forEach((s, i) => {
        g.append(el('div', { class: 'st-row' },
          el('span', { class: 'st-name' }, el('span', { class: 'st-op', text: i ? '+ ' : '' }), names[i]),
          vec(add[i], { bw: 3, gap: 1, h: 30, max: amax, name: names[i] + ' adds' }),
          el('span', { class: 'st-op', text: '=' }),
          vec(s.x[pos], { bw: 3, gap: 1, h: 30, max: smax, name: 'stream after ' + names[i].toLowerCase() }),
          topBars(TModel.lens(model, s.x[pos]).probs, 2)));
      });
      clear(table).append(g);
      // layer norm on the final stream
      const raw = tr.xfinal[pos], st = tr.lnfStats[pos];
      const sd0 = Math.sqrt(Array.from(raw).reduce((a, v) => a + (v - st.mean) * (v - st.mean), 0) / raw.length);
      clear(ln).append(
        el('div', { class: 'fig-h', text: 'Layer normalisation, here on the final stream before the read-out' }),
        el('div', { class: 'st-lnrow' },
          el('span', { class: 'muted' }, 'the stream: mean ', el('b', { class: 'num', text: fmt.signed(st.mean, 2) }), ', spread ', el('b', { class: 'num', text: fmt.num(sd0, 2) })),
          vec(raw, { bw: 3, gap: 1, h: 30, name: 'stream' }),
          el('span', { class: 'muted' }, 'normalised copy: mean 0, spread 1, then a learned stretch'),
          vec(tr.lnf[pos], { bw: 3, gap: 1, h: 30, name: 'normalised stream' })));
    };
  });

  // --------------------------------- Figure 13: logits, temperature, sampling
  figure('fig-readout', (root) => {
    const body = $('.fig-body', root);
    const mk = (id, label, min, max, step, get, put, show) => {
      const input = el('input', { type: 'range', id, min, max, step });
      const out = el('output', { for: id });
      input.addEventListener('input', () => put(+input.value));
      return { node: el('div', { class: 'ctl' }, el('label', { for: id }, label, out), input), sync: () => { input.value = get(); out.textContent = show(get()); } };
    };
    const cT = mk('ro-temp', 'Temperature', 0, 3, 0.05, () => S.temp, (v) => set({ temp: v }), (v) => (v < 0.01 ? '0 (always the top token)' : v.toFixed(2)));
    const cK = mk('ro-topk', 'Top-k', 0, 10, 1, () => S.topk, (v) => set({ topk: v }), (v) => (v ? 'keep the ' + v + ' likeliest' : 'off'));
    const cP = mk('ro-topp', 'Top-p', 0.1, 1, 0.01, () => S.topp, (v) => set({ topp: v }), (v) => (v < 1 ? 'keep ' + Math.round(v * 100) + '% of the probability' : 'off'));
    const table = el('div', { class: 'ro-table' });
    let counts = null, countKey = '';
    const draw100 = el('button', { class: 'btn primary', type: 'button', text: 'Draw 100 tokens', onclick: () => {
      const c = App.ctx; const p = App.shape(c.tr.logits[c.T - 1]).p;
      counts = new Int32Array(p.length);
      for (let i = 0; i < 100; i++) counts[App.draw(p)]++;
      countKey = c.S.ids.join(',') + '|' + S.temp + '|' + S.topk + '|' + S.topp + '|' + Array.from(S.off).join() + '|' + S.ckpt;
      set({});
    } });
    const reset = el('button', { class: 'btn', type: 'button', text: 'Reset the controls', onclick: () => set({ temp: 1, topk: 0, topp: 1 }) });
    body.append(el('div', { class: 'ro-ctl' }, cT.node, cK.node, cP.node), table, el('div', { class: 'btn-row', style: { marginTop: '14px' } }, draw100, reset,
      el('span', { class: 'muted', text: 'These settings also apply to “Let the model pick” in Figure 1 and to the stories in Figure 14.' })));
    return (ctx) => {
      cT.sync(); cK.sync(); cP.sync();
      const lg = ctx.tr.logits[ctx.T - 1];
      const base = ctx.next;
      const sh = App.shape(lg);
      const key = ctx.S.ids.join(',') + '|' + S.temp + '|' + S.topk + '|' + S.topp + '|' + Array.from(S.off).join() + '|' + S.ckpt;
      const haveCounts = counts && key === countKey;
      const order = Array.from(base.keys()).sort((a, b) => lg[b] - lg[a]);
      const shown = order.slice(0, 8);
      let lmax = 1e-9; for (const id of shown) lmax = Math.max(lmax, Math.abs(lg[id]));
      clear(table).append(el('div', { class: 'ro-h' }, el('span', { text: 'token' }), el('span', { text: 'score (logit)' }),
        el('span', { text: 'probability at temperature 1' }), el('span', { text: 'probability with your settings' }), el('span', { text: haveCounts ? 'drawn, of 100' : '' })));
      const rowFor = (label, l, p0, p1, n, cut) => el('div', { class: 'ro-row' + (cut ? ' cut' : '') }, label,
        l == null ? el('span') : el('span', { class: 'ro-cell' }, el('span', { class: 'dbar' }, el('u'), el('i', { style: l >= 0 ? { left: '50%', width: (l / lmax * 50) + '%' } : { left: (50 + l / lmax * 50) + '%', width: (-l / lmax * 50) + '%' } })), el('span', { class: 'num', text: fmt.signed(l, 1) })),
        el('span', { class: 'ro-cell' }, el('span', { class: 'meter' }, el('i', { style: { width: (p0 * 100) + '%' } })), el('span', { class: 'num', text: fmt.pct(p0) })),
        el('span', { class: 'ro-cell' }, el('span', { class: 'meter strong' }, el('i', { style: { width: (p1 * 100) + '%' } })), el('span', { class: 'num', text: cut ? 'removed' : fmt.pct(p1) })),
        el('span', { class: 'num ro-n', text: n == null ? '' : n }));
      let rest0 = 0, rest1 = 0, restN = 0;
      for (const id of order) {
        if (shown.includes(id)) continue;
        rest0 += base[id]; rest1 += sh.p[id]; if (haveCounts) restN += counts[id];
      }
      for (const id of shown) table.append(rowFor(tok(id), lg[id], base[id], sh.p[id], haveCounts ? counts[id] : null, !sh.keep[id]));
      table.append(rowFor(el('span', { class: 'muted', text: 'the other ' + (order.length - shown.length) }), null, rest0, rest1, haveCounts ? restN : null, false));
    };
  });

  // ------------------------------------------- Figure 14: writing whole stories
  figure('fig-story', (root) => {
    const body = $('.fig-body', root);
    const list = el('div', { class: 'sy-list' });
    const tally = el('p', { class: 'sy-tally', 'aria-live': 'polite' });
    let stories = [], stat = { ok: 0, wrong: 0, bad: 0, n: 0 }, key = '';
    const settingsKey = () => S.temp + '|' + S.topk + '|' + S.topp + '|' + Array.from(S.off).sort().join() + '|' + S.ckpt;
    function writeOne() {
      const model = App.ctx.model;
      // knock-outs tied to token positions belong to one prompt, not to new stories, so only whole parts count here
      const st = TModel.stepper(model, App.ablation());
      const ids = [stoi['<s>']], probs = [1];
      while (ids.length < CFG.n_ctx && vocab[ids[ids.length - 1]] !== '<end>') {
        const out = st.push(ids[ids.length - 1]);
        const id = App.draw(App.shape(out.logits).p);
        probs.push(out.probs[id]);
        ids.push(id);
      }
      const words = ids.map((i) => vocab[i]);
      const audit = World.audit(words);
      for (const a of audit) {
        if (a.status === 'recall-ok') stat.ok++; else if (a.status === 'recall-wrong') stat.wrong++; else if (a.status === 'malformed') stat.bad++;
      }
      stat.n++;
      return { words, probs, audit };
    }
    function go(n) {
      if (key !== settingsKey()) { stories = []; stat = { ok: 0, wrong: 0, bad: 0, n: 0 }; key = settingsKey(); }
      for (let i = 0; i < n; i++) stories.unshift(writeOne());
      stories = stories.slice(0, 4);
      draw();
    }
    const LABEL = { 'fact': ['new', 'states something new'], 'prior': ['habit', 'nothing was stated, the model went by habit'], 'recall-ok': ['✓ kept', 'agrees with what the story said'],
      'recall-wrong': ['✗ contradiction', 'contradicts what the story said earlier'], 'malformed': ['✗ not a sentence', 'breaks the grammar of the toy language'] };
    function draw() {
      clear(list);
      if (!stories.length) list.append(el('p', { class: 'muted', text: 'Press “Write a story”.' }));
      for (const s of stories) {
        const line = el('div', { class: 'sy-story' });
        const byAt = {}; for (const a of s.audit) byAt[a.at] = a;
        let i = 1;
        line.append(el('span', { class: 'sy-sent' }, el('span', { class: 'sy-toks' }, tok('<s>'))));
        while (i < s.words.length) {
          const a = byAt[i];
          const n = s.words[i] === '<end>' ? 1 : Math.min(4, s.words.length - i);
          const toks = el('span', { class: 'sy-toks' });
          for (let j = i; j < i + n; j++) {
            const t = el('span', { class: 'sy-t', tabindex: 0 }, tok(s.words[j]), el('span', { class: 'meter' }, el('i', { style: { width: (s.probs[j] * 100) + '%' } })));
            const p = s.probs[j], w = s.words[j];
            tip(t, () => tipRows(fmt.pct(p), 'the probability the model gave “' + w + '” when it picked it'));
            toks.append(t);
          }
          const lab = a ? LABEL[a.status] : null;
          line.append(el('span', { class: 'sy-sent' + (a && a.status.includes('wrong') || a && a.status === 'malformed' ? ' wrong' : '') }, toks,
            lab ? el('span', { class: 'sy-tag ' + (a.status === 'recall-ok' ? 'ok' : a.status === 'recall-wrong' || a.status === 'malformed' ? 'no' : ''), title: lab[1], text: lab[0] + (a.status === 'recall-wrong' ? ' (was ' + a.expected + ')' : '') }) : null));
          i += n;
        }
        list.append(line);
      }
      clear(tally);
      if (stat.n) {
        const look = stat.ok + stat.wrong;
        tally.append('In ', el('b', { text: stat.n + (stat.n === 1 ? ' story' : ' stories') }), ' with these settings: ',
          look ? el('span', null, el('b', { text: stat.wrong }), ' of ' + look + ' sentences that had to agree with the story contradicted it') : 'no sentence had to agree with an earlier one yet',
          stat.bad ? el('span', null, ', and ', el('b', { text: stat.bad }), ' broke the grammar') : '', '.');
      }
    }
    body.append(el('div', { class: 'btn-row' },
      el('button', { class: 'btn primary', type: 'button', text: 'Write a story', onclick: () => go(1) }),
      el('button', { class: 'btn', type: 'button', text: 'Write 50 and count', onclick: () => go(50) }),
      el('span', { class: 'muted', id: 'sy-set' })), list, tally);
    return (ctx) => {
      $('#sy-set', body).textContent = 'Temperature ' + S.temp.toFixed(2) + (S.topk ? ', top-k ' + S.topk : '') + (S.topp < 1 ? ', top-p ' + S.topp.toFixed(2) : '')
        + (ctx.intact ? '' : ', ' + S.off.size + ' part' + (S.off.size > 1 ? 's' : '') + ' switched off') + (ctx.trained ? '' : ', model at training step ' + fmt.int(ctx.model.step));
      if (key !== settingsKey()) { stories = []; stat = { ok: 0, wrong: 0, bad: 0, n: 0 }; key = settingsKey(); go(1); }
    };
  });

  // ------------------------------------------------- Figure 15: training
  figure('fig-training', (root) => {
    const body = $('.fig-body', root);
    const cks = PACK.checkpoints, curve = PACK.train.curve, steps = PACK.train.steps;
    const plot = el('div', { class: 'tr-plot' });
    const info = el('div', { class: 'tr-info' });
    const slider = el('input', { type: 'range', id: 'tr-ck', min: 0, max: cks.length - 1, step: 1 });
    const out = el('output', { for: 'tr-ck' });
    slider.addEventListener('input', () => { stop(); set({ ckpt: +slider.value }); });
    let timer = null;
    const play = el('button', { class: 'btn primary', type: 'button', text: 'Play training', onclick: () => {
      if (timer) return stop();
      play.textContent = 'Pause';
      let i = S.ckpt >= cks.length - 1 ? 0 : S.ckpt;
      set({ ckpt: i });
      timer = setInterval(() => { i++; if (i >= cks.length) return stop(); set({ ckpt: i }); }, 800);
    } });
    function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play training'; } }
    const back = el('button', { class: 'btn', type: 'button', text: 'Back to the trained model', onclick: () => { stop(); set({ ckpt: App.LAST }); } });
    body.append(el('div', { class: 'tr' }, el('div', null, plot,
      el('div', { class: 'ctl', style: { marginTop: '8px' } }, el('label', { for: 'tr-ck' }, 'Training step', out), slider),
      el('div', { class: 'btn-row', style: { marginTop: '10px' } }, play, back)), info));

    const W = 620, Hh = 210, padL = 44, padR = 14, padT = 22, padB = 10;
    const H2 = 150, padT2 = 22, padB2 = 34;
    const lx = (s) => padL + (Math.log10(Math.max(1, s)) / Math.log10(steps)) * (W - padL - padR);
    const yMax = Math.max(3.3, cks[0].ce), yMin = 0.9;
    const ly = (v) => padT + (1 - (Math.min(yMax, v) - yMin) / (yMax - yMin)) * (Hh - padT - padB);
    const ly2 = (v) => padT2 + (1 - v) * (H2 - padT2 - padB2);
    const floor = cks[cks.length - 1].floor;

    return (ctx) => {
      const k = ctx.S.ckpt, ck = cks[k];
      slider.value = k; out.textContent = fmt.int(ck.step) + ' of ' + fmt.int(steps);
      const pick = (i) => { stop(); set({ ckpt: i }); };
      // panel 1: the loss
      const svg = sv('svg', { class: 'trc', viewBox: `0 0 ${W} ${Hh}`, width: '100%', role: 'img', 'aria-label': 'Loss during training' });
      svg.append(sv('text', { class: 'ttl', x: 0, y: 12, text: 'Loss (lower is better)' }));
      for (const v of [1, 2, 3]) svg.append(sv('line', { class: 'grid', x1: padL, x2: W - padR, y1: ly(v), y2: ly(v) }), sv('text', { class: 'tick', x: padL - 8, y: ly(v) + 4, 'text-anchor': 'end', text: v.toFixed(1) }));
      svg.append(sv('line', { class: 'floor', x1: padL, x2: W - padR, y1: ly(floor), y2: ly(floor) }),
        sv('text', { class: 'tick', x: padL + 6, y: ly(floor) - 7, text: 'a predictor that knows the rules exactly: ' + floor.toFixed(2) }));
      let d = '';
      curve.forEach(([s, v], i) => { d += (i ? 'L' : 'M') + lx(s).toFixed(1) + ' ' + ly(v).toFixed(1); });
      svg.append(sv('path', { class: 'loss', d }));
      svg.append(sv('line', { class: 'cursor', x1: lx(ck.step), x2: lx(ck.step), y1: padT, y2: Hh }));
      // panel 2: share of lookups the model gets right, from the saved models
      const svg2 = sv('svg', { class: 'trc', viewBox: `0 0 ${W} ${H2}`, width: '100%', role: 'img', 'aria-label': 'Share of lookups answered correctly during training' });
      svg2.append(sv('text', { class: 'ttl', x: 0, y: 12, text: 'Lookups right: the answer was in the story, and the model found it' }));
      for (const v of [0, 0.5, 1]) svg2.append(sv('line', { class: 'grid', x1: padL, x2: W - padR, y1: ly2(v), y2: ly2(v) }), sv('text', { class: 'tick', x: padL - 8, y: ly2(v) + 4, 'text-anchor': 'end', text: Math.round(v * 100) + '%' }));
      for (const s of [1, 10, 100, 1000, 10000]) if (s <= steps) svg2.append(sv('text', { class: 'tick', x: lx(s), y: H2 - padB2 + 16, 'text-anchor': 'middle', text: fmt.int(s) }));
      svg2.append(sv('text', { class: 'tick', x: W - padR, y: H2 - 4, 'text-anchor': 'end', text: 'training step (' + PACK.train.batch + ' stories per step), drawn on a scale that stretches the early steps' }));
      let d2 = '';
      cks.forEach((c, i) => { d2 += (i ? 'L' : 'M') + lx(c.step).toFixed(1) + ' ' + ly2(c.recall_acc).toFixed(1); });
      svg2.append(sv('path', { class: 'loss', d: d2 }), sv('line', { class: 'cursor', x1: lx(ck.step), x2: lx(ck.step), y1: 0, y2: H2 - padB2 }));
      cks.forEach((c, i) => {
        for (const [host, y] of [[svg, ly(c.ce)], [svg2, ly2(c.recall_acc)]]) {
          const g = sv('circle', { class: 'ck' + (i === k ? ' on' : ''), cx: lx(c.step), cy: y, r: i === k ? 6 : 3.5 });
          const hit = sv('circle', { cx: lx(c.step), cy: y, r: 11, fill: 'transparent', style: { cursor: 'pointer' } });
          const say = () => tipRows('step ' + fmt.int(c.step), 'loss ' + c.ce.toFixed(2), 'lookups right: ' + fmt.pct(c.recall_acc));
          hit.addEventListener('click', () => pick(i));
          hit.addEventListener('pointerenter', (e) => tipShow(hit, say, e));
          hit.addEventListener('pointerleave', tipHide);
          host.append(g, hit);
        }
      });
      clear(plot).append(svg, svg2);
      const meter = (label, v, target, note) => el('div', { class: 'tr-m' }, el('span', { text: label }),
        el('span', { class: 'meter tall' }, el('i', { style: { width: (v * 100) + '%' } }), target != null ? el('u', { style: { left: 'min(' + (target * 100) + '%, 100% - 2px)' } }) : null),
        el('span', { class: 'num', text: fmt.pct(v) }), note ? el('small', { text: note }) : null);
      clear(info).append(
        el('div', { class: 'fig-h', text: 'The model after ' + fmt.int(ck.step) + (ck.step === 1 ? ' step' : ' steps') }),
        el('div', { class: 'tr-ms' },
          el('div', { class: 'tr-loss' }, 'Loss ', el('b', { class: 'num', text: ck.ce.toFixed(2) }), el('small', { text: ' started at ' + cks[0].ce.toFixed(2) + ', cannot go below ' + floor.toFixed(2) })),
          meter('Lookups right', ck.recall_acc, null, null),
          meter('Habit', ck.prior_pfav, PACK.world.p_fav, 'the probability given to a person’s usual drink or animals when the story states nothing; the tick is the true 80%')),
        el('div', { class: 'fig-h' }, 'Its answer to the current prompt'), el('div', { style: { height: '6px' } }), topBars(ctx.next, 3),
        el('div', { class: 'fig-h', text: 'Where head ' + (App.LOOKUP[0] + 1) + '.' + (App.LOOKUP[1] + 1) + ' looks at this point' }), el('div', { style: { height: '6px' } }),
        App.matrix(ctx, App.LOOKUP[0], App.LOOKUP[1], { cell: Math.max(4, Math.min(11, Math.floor(130 / ctx.T))) }));
    };
  });

  // ------------------------------------------ Figure 16: three attention masks
  figure('fig-masks', (root) => {
    const body = $('.fig-body', root);
    const n = 6;
    const grid = (open, rowsN, colsN, rl, cl, cs = 20) => {
      const lw = 16, lt = 16;
      const svg = sv('svg', { class: 'mk', viewBox: `0 0 ${lw + colsN * cs + 2} ${lt + rowsN * cs + 2}`, width: lw + colsN * cs + 2, height: lt + rowsN * cs + 2, role: 'img' });
      for (let i = 0; i < rowsN; i++) for (let j = 0; j < colsN; j++) svg.append(sv('rect', { class: open(i, j) ? 'open' : 'shut', x: lw + j * cs + 1, y: lt + i * cs + 1, width: cs - 2, height: cs - 2, rx: 3 }));
      svg.append(sv('text', { x: lw + (colsN * cs) / 2, y: 10, 'text-anchor': 'middle', text: cl }), sv('text', { x: 10, y: lt + (rowsN * cs) / 2, 'text-anchor': 'middle', transform: `rotate(-90 10 ${lt + (rowsN * cs) / 2})`, text: rl }));
      return svg;
    };
    const card = (title, svgs, lines) => el('div', { class: 'mk-card' }, el('div', { class: 'mk-svgs' }, svgs), el('div', null, el('b', { text: title }), lines.map((t) => el('p', { text: t }))));
    body.append(el('div', { class: 'mks' },
      card('Decoder only (the GPT family, Llama, and the model on this page)', [grid((i, j) => j <= i, n, n, 'reader', 'read')],
        ['Each token reads itself and earlier tokens. Trained to predict the next token. Built to continue a text, so it can write.']),
      card('Encoder only (BERT)', [grid(() => true, n, n, 'reader', 'read')],
        ['Each token reads every token, in both directions. Trained to fill in words that were blanked out. Not built to write text, but gives good vectors for a whole text, which is what search and classification need.']),
      card('Encoder and decoder (the original transformer)', [grid(() => true, 4, 4, 'input', 'input', 15), grid((i, j) => j <= i, n, n, 'output', 'output', 15), grid(() => true, n, 4, 'output', 'input', 15)],
        ['The input is read in both directions. The output is written token by token, and each output token also reads the whole input (cross-attention, right). Built for turning one text into another, such as translation.'])),
      el('div', { class: 'legend', style: { marginTop: '12px' } }, el('span', null, el('i', { style: { background: 'var(--ink)' } }), 'may read'), el('span', null, el('i', { style: { background: 'var(--surface-2)', border: '1px solid var(--line-2)' } }), 'hidden')));
    return null;
  });

  // ------------------------------------ Figure 17: with and without the text
  figure('fig-rag', (root) => {
    const body = $('.fig-body', root);
    const model = App.getModel(App.LAST);
    const run = (text) => { const ids = App.ids(text); return TModel.forward(model, ids).probs[ids.length - 1]; };
    const side = (title, promptParts, text, note) => el('div', { class: 'rg-side' },
      el('div', { class: 'fig-h', text: title }),
      el('div', { class: 'tokrow', style: { marginTop: '8px' } }, promptParts),
      el('div', { class: 'fig-h', text: 'The model’s answer' }), el('div', { style: { height: '6px' } }), topBars(run(text), 3),
      el('p', { class: 'muted', style: { margin: '10px 0 0' }, text: note }));
    const t = (w, cls) => tok(w, { cls });
    const q = ['Emil', 'orders'];
    const doc = ['Emil', 'likes', 'water', '.'];
    body.append(el('div', { class: 'rg' },
      side('The question alone', [t('<s>'), ...q.map((w) => t(w))], '<s> Emil orders',
        'Nothing to read, so the model answers from its weights: Emil’s usual drink. Fluent, confident, and wrong whenever the truth is not the usual case.'),
      side('The question, with a retrieved fact put in front of it', [t('<s>'), ...doc.map((w) => t(w, 'doc')), ...q.map((w) => t(w))], '<s> Emil likes water . Emil orders',
        'Same model, same weights. The fact is now in the prompt, the lookup head finds it, and the answer follows the text.')));
    return null;
  });
})();
