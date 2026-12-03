/* ---------------------------------------------------------------------------
   Shared plumbing for the page: DOM helpers, the tooltip, number formatting,
   the application state, and the small drawing components every figure uses
   (token chips, vectors drawn as bar strips, word-swap menus).
--------------------------------------------------------------------------- */
const App = (() => {
  'use strict';

  // ------------------------------------------------------------------ DOM
  const SVGNS = 'http://www.w3.org/2000/svg';
  function build(node, attrs, kids) {
    if (attrs) {
      for (const k in attrs) {
        const v = attrs[k];
        if (v == null || v === false) continue;
        if (k === 'class') node.setAttribute('class', v);
        else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
        else if (k === 'text') node.textContent = v;
        else if (k === 'html') node.innerHTML = v;
        else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
        else if (k === 'data') for (const d in v) node.dataset[d] = v[d];
        else node.setAttribute(k, v === true ? '' : v);
      }
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      node.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }
  const el = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
  const sv = (tag, attrs, ...kids) => build(document.createElementNS(SVGNS, tag), attrs, kids);
  const clear = (node) => { while (node.firstChild) node.removeChild(node.firstChild); return node; };
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  // ------------------------------------------------------------- formatting
  const fmt = {
    pct(p) {
      if (!(p > 0)) return '0%';
      if (p < 0.001) return '<0.1%';
      if (p > 0.9995) return '>99.9%';
      if (p >= 0.995 || p < 0.1) return (p * 100).toFixed(1) + '%';
      return Math.round(p * 100) + '%';
    },
    pct1(p) { return p > 0.9995 ? '>99.9%' : (p * 100).toFixed(1) + '%'; },
    num(x, d = 2) {
      if (x === -Infinity) return '−∞';
      const s = Math.abs(x).toFixed(d);
      return (x < 0 && Number(s) !== 0 ? '−' : '') + s;
    },
    signed(x, d = 2) {
      const s = Math.abs(x).toFixed(d);
      return (Number(s) === 0 ? '' : x < 0 ? '−' : '+') + s;
    },
    int(n) { return n.toLocaleString('en-US'); },
  };

  // ---------------------------------------------------------------- tooltip
  const tipEl = el('div', { class: 'tip', role: 'tooltip' });
  let tipFor = null;
  function tipShow(target, content, evt) {
    clear(tipEl);
    const c = typeof content === 'function' ? content() : content;
    if (c == null) return tipHide();
    build(tipEl, null, [c]);
    tipEl.classList.add('show');
    tipFor = target;
    const r = evt && evt.clientX != null && evt.pointerType !== undefined && evt.type !== 'focus'
      ? { left: evt.clientX, right: evt.clientX, top: evt.clientY - 6, bottom: evt.clientY + 14 }
      : target.getBoundingClientRect();
    const tw = tipEl.offsetWidth, th = tipEl.offsetHeight;
    let x = (r.left + r.right) / 2 - tw / 2;
    let y = r.top - th - 8;
    if (y < 6) y = r.bottom + 10;
    x = Math.max(6, Math.min(window.innerWidth - tw - 6, x));
    tipEl.style.left = x + 'px';
    tipEl.style.top = y + 'px';
  }
  function tipHide() { tipEl.classList.remove('show'); tipFor = null; }
  /** Give `node` a tooltip. `content` is a Node, a string, or a function returning either. */
  function tip(node, content) {
    node.addEventListener('pointerenter', (e) => tipShow(node, content, e));
    node.addEventListener('pointermove', (e) => { if (tipFor === node) tipShow(node, content, e); });
    node.addEventListener('pointerleave', tipHide);
    node.addEventListener('focus', (e) => tipShow(node, content, e));
    node.addEventListener('blur', tipHide);
    return node;
  }
  const tipRows = (value, label, extra) => el('span', null,
    el('span', { class: 'tv', text: value }), el('span', { class: 'tl', text: label }),
    extra ? el('span', { class: 'tl', text: extra }) : null);

  // ------------------------------------------------------------------ model
  const PACK = TL_PACK;
  World.init(PACK);
  const vocab = PACK.vocab;
  const stoi = World.stoi;
  const LAST = PACK.checkpoints.length - 1;
  const models = [];
  const getModel = (i) => models[i] || (models[i] = TModel.load(PACK, i));
  const CFG = PACK.cfg;
  const ids = (text) => text.trim().split(/\s+/).map((w) => stoi[w]);

  // ------------------------------------------------------------------ state
  const S = {
    ids: [],            // the prompt, as token ids
    pos: null,          // the token whose reading we inspect; null means the last one
    layer: CFG.n_layer - 1,
    head: 0,
    off: new Set(),     // knocked-out parts: 'h<layer>.<head>' or 'm<layer>'
    offAt: {},          // a head knocked out at some positions only: { '<layer>.<head>': [positions] }
    ckpt: LAST,
    temp: 1,
    topk: 0,            // 0 = off
    topp: 1,            // 1 = off
  };
  let ctx = null;
  const subs = [];
  let scheduled = false;

  /** The current knock-outs in the form the model's forward pass takes. */
  function ablation(extraHead) {
    const heads = new Set(), mlps = new Set(), at = {};
    for (const k of S.off) { if (k[0] === 'h') heads.add(k.slice(1)); else mlps.add(Number(k.slice(1))); }
    for (const k in S.offAt) at[k] = new Set(S.offAt[k]);
    if (extraHead) heads.add(extraHead);
    return { ablateHeads: heads, ablateMlps: mlps, ablateAt: at };
  }

  function compute() {
    const model = getModel(S.ckpt);
    const tr = TModel.forward(model, S.ids, ablation());
    const T = S.ids.length;
    const words = S.ids.map((i) => vocab[i]);
    const pos = S.pos == null || S.pos >= T ? T - 1 : S.pos;
    const next = tr.probs[T - 1];
    let top = 0;
    for (let i = 1; i < next.length; i++) if (next[i] > next[top]) top = i;
    ctx = {
      S, model, tr, T, words, pos, next, top,
      rules: World.analyse(words),
      full: T >= CFG.n_ctx,
      ended: words[T - 1] === '<end>',
      trained: S.ckpt === LAST,
      intact: S.off.size === 0 && Object.keys(S.offAt).length === 0,
    };
    return ctx;
  }

  function render() {
    scheduled = false;
    const active = document.activeElement;
    const fk = active && active.dataset ? active.dataset.fk : null;
    for (const fn of subs) {
      try { fn(ctx); } catch (err) { console.error(err); }
    }
    if (fk && !document.contains(active)) {
      const again = document.querySelector('[data-fk="' + fk + '"]');
      if (again) again.focus({ preventScroll: true });
    }
  }
  function schedule() { if (!scheduled) { scheduled = true; requestAnimationFrame(render); } }

  /** Change the state; everything on the page redraws from the new state. */
  function set(patch) {
    // a knock-out tied to token positions makes no sense once the prompt has changed
    if (patch.ids && !patch.offAt && Object.keys(S.offAt).length && patch.ids.join() !== S.ids.join()) S.offAt = {};
    Object.assign(S, patch);
    if (S.ids.length > CFG.n_ctx) S.ids = S.ids.slice(0, CFG.n_ctx);
    if (!S.ids.length) S.ids = [stoi['<s>']];
    if (S.pos != null && S.pos >= S.ids.length) S.pos = null;
    compute();
    schedule();
  }
  function subscribe(fn) { subs.push(fn); }
  /** Register a figure. `make(root)` builds the static parts and returns a render(ctx) function. */
  function figure(id, make) {
    const root = document.getElementById(id);
    if (!root) return;
    const render1 = make(root);
    if (render1) subscribe(render1);
  }

  // ----------------------------------------------------------- prompt edits
  const canAppend = () => S.ids.length < CFG.n_ctx && vocab[S.ids[S.ids.length - 1]] !== '<end>';
  function append(id) { if (canAppend()) set({ ids: S.ids.concat([id]), pos: null }); }
  function backspace() { if (S.ids.length > 1) set({ ids: S.ids.slice(0, -1), pos: null }); }
  function replaceAt(i, id) { const a = S.ids.slice(); a[i] = id; set({ ids: a }); }
  function cutAfter(i) { set({ ids: S.ids.slice(0, i + 1), pos: null }); }
  function setPrompt(text) { set({ ids: ids(text), pos: null }); }

  /** Sample a token id from probabilities after temperature / top-k / top-p. */
  function shape(logits, temp = S.temp, topk = S.topk, topp = S.topp) {
    const n = logits.length;
    let p;
    if (temp <= 0.001) {
      p = new Float64Array(n); let m = 0;
      for (let i = 1; i < n; i++) if (logits[i] > logits[m]) m = i;
      p[m] = 1;
    } else p = TModel.softmax(logits, temp);
    const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
    const keep = new Uint8Array(n).fill(1);
    if (topk > 0) order.forEach((id, r) => { if (r >= topk) keep[id] = 0; });
    if (topp < 1) {
      let acc = 0;
      order.forEach((id) => { if (acc >= topp) keep[id] = 0; acc += p[id]; });
    }
    let z = 0;
    for (let i = 0; i < n; i++) { if (!keep[i]) p[i] = 0; z += p[i]; }
    for (let i = 0; i < n; i++) p[i] /= z;
    return { p, keep, order };
  }
  function draw(p) {
    let r = Math.random(), acc = 0;
    for (let i = 0; i < p.length; i++) { acc += p[i]; if (r < acc) return i; }
    return p.length - 1;
  }

  // ------------------------------------------------------------- components
  const SPECIAL = new Set(['<s>', '<end>']);
  /** A token chip. opts: {button, cls, fk, onclick, title} */
  function tok(id, opts = {}) {
    const w = typeof id === 'number' ? vocab[id] : id;
    const cls = 'tok' + (SPECIAL.has(w) ? ' special' : '') + (opts.cls ? ' ' + opts.cls : '');
    const attrs = { class: cls, text: w };
    if (opts.fk) attrs.data = { fk: opts.fk };
    if (opts.button || opts.onclick) {
      attrs.type = 'button';
      if (opts.onclick) attrs.onclick = opts.onclick;
      if (opts.label) attrs['aria-label'] = opts.label;
      return el('button', attrs);
    }
    return el('span', attrs);
  }

  /**
   * Draw a vector as a strip of bars: one bar per number, up for positive, down for negative.
   * opts: {cls: 'x'|'q'|'k'|'v', max, bw, gap, h, name}
   */
  function vec(values, opts = {}) {
    const n = values.length;
    const bw = opts.bw || 3, gap = opts.gap == null ? 1 : opts.gap, h = opts.h || 28;
    const w = n * (bw + gap) - gap;
    let max = opts.max;
    if (!max) { max = 1e-9; for (let i = 0; i < n; i++) max = Math.max(max, Math.abs(values[i])); }
    const mid = h / 2, amp = h / 2 - 0.5;
    const s = sv('svg', { class: 'vs ' + (opts.cls || 'x'), width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: 'img',
      'aria-label': (opts.name || 'vector') + ' with ' + n + ' numbers' });
    let d = '';
    for (let i = 0; i < n; i++) {
      const hh = Math.min(amp, (Math.abs(values[i]) / max) * amp);
      if (hh < 0.4) continue;
      const x = i * (bw + gap), y = values[i] >= 0 ? mid - hh : mid;
      d += `M${x} ${y.toFixed(2)}h${bw}v${hh.toFixed(2)}h${-bw}z`;
    }
    s.appendChild(sv('line', { class: 'mid', x1: 0, x2: w, y1: mid, y2: mid }));
    s.appendChild(sv('path', { d, fill: 'var(--c)' }));
    if (opts.name !== false) {
      const show = (e) => {
        const r = s.getBoundingClientRect();
        const i = Math.max(0, Math.min(n - 1, Math.floor(((e.clientX - r.left) / r.width) * n)));
        tipShow(s, tipRows(fmt.signed(values[i], 2), (opts.name || 'vector') + ', number ' + (i + 1) + ' of ' + n), e);
      };
      s.addEventListener('pointermove', show);
      s.addEventListener('pointerleave', tipHide);
    }
    return s;
  }
  /** A scale for a set of vectors that a few extreme numbers cannot flatten: the 98th percentile of |value|. */
  function robustMax(...vecs) {
    const all = [];
    for (const v of vecs.flat()) for (let i = 0; i < v.length; i++) all.push(Math.abs(v[i]));
    all.sort((a, b) => a - b);
    return Math.max(1e-9, all[Math.min(all.length - 1, Math.floor(all.length * 0.98))]);
  }
  const maxAbs = (...vecs) => { let m = 1e-9; for (const v of vecs.flat()) for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i])); return m; };

  // -------------------------------------------------------------- word menu
  let menuEl = null;
  function closeMenu() { if (menuEl) { menuEl.remove(); menuEl = null; document.removeEventListener('pointerdown', onDocDown, true); document.removeEventListener('keydown', onMenuKey, true); } }
  function onDocDown(e) { if (menuEl && !menuEl.contains(e.target)) closeMenu(); }
  let menuAnchor = null;
  function onMenuKey(e) {
    if (e.key === 'Escape') { closeMenu(); if (menuAnchor && document.contains(menuAnchor)) menuAnchor.focus(); e.preventDefault(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const items = $$('button', menuEl); const i = items.indexOf(document.activeElement);
      const j = (i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      items[j].focus(); e.preventDefault();
    }
  }
  /** Open a menu under `anchor` that lets the reader swap the word at position i. */
  function wordMenu(anchor, i) {
    closeMenu();
    const w = vocab[S.ids[i]];
    const g = World.groupOf(w);
    const G = World.groups;
    const options = g === 'name' ? G.names : g === 'verb' ? G.verbs : g === 'drink' ? G.drinks : g === 'animal' ? G.animals : [];
    const fk = anchor.dataset.fk;
    const items = [];
    if (options.length) {
      items.push(el('div', { class: 'menu-h', text: 'Change this word to' }));
      for (const o of options) {
        items.push(el('button', { type: 'button', text: o, 'aria-current': o === w ? 'true' : null,
          onclick: () => { closeMenu(); replaceAt(i, stoi[o]); refocus(fk); } }));
      }
      items.push(el('hr'));
    }
    if (i < S.ids.length - 1) {
      items.push(el('button', { type: 'button', class: 'plain', text: 'End the prompt here',
        onclick: () => { closeMenu(); cutAfter(i); refocus(fk); } }));
    }
    if (i > 0) {
      items.push(el('button', { type: 'button', class: 'plain', text: 'Remove this and what follows',
        onclick: () => { closeMenu(); cutAfter(i - 1); } }));
    }
    if (!items.length) return;
    menuEl = el('div', { class: 'menu', role: 'menu' }, items);
    document.body.appendChild(menuEl);
    const r = anchor.getBoundingClientRect();
    const mw = menuEl.offsetWidth, mh = menuEl.offsetHeight;
    let x = r.left + window.scrollX;
    x = Math.max(8 + window.scrollX, Math.min(window.scrollX + document.documentElement.clientWidth - mw - 8, x));
    let y = r.bottom + window.scrollY + 6;
    if (r.bottom + mh + 12 > window.innerHeight && r.top - mh - 6 > 0) y = r.top + window.scrollY - mh - 6;
    menuEl.style.left = x + 'px';
    menuEl.style.top = y + 'px';
    menuAnchor = anchor;
    const cur = $('button[aria-current="true"]', menuEl) || $('button', menuEl);
    if (cur) cur.focus({ preventScroll: true });
    // the pointerdown of the click that opened the menu is already over, so listening from now on is safe
    document.addEventListener('pointerdown', onDocDown, true);
    document.addEventListener('keydown', onMenuKey, true);
  }
  function refocus(fk) {
    if (!fk) return;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const n = document.querySelector('[data-fk="' + fk + '"]');
      if (n) n.focus({ preventScroll: true });
    }));
  }

  /** An editable row of the prompt's tokens. Click a word to swap it. */
  function promptRow(ctx, prefix, extraCls) {
    const bad = ctx.rules.ok ? -1 : ctx.rules.errorAt;
    return ctx.words.map((w, i) => {
      const fk = prefix + i;
      const b = tok(w, { button: true, fk, cls: (i === bad ? 'bad ' : '') + (extraCls ? extraCls(i) : ''),
        label: w + ', token ' + (i + 1) + '. Press to change.' });
      b.addEventListener('click', () => wordMenu(b, i));
      return b;
    });
  }

  function start() {
    document.body.appendChild(tipEl);
    window.addEventListener('scroll', () => { tipHide(); }, { passive: true });
    compute();
    render();
  }

  return {
    el, sv, clear, $, $$, fmt, tip, tipShow, tipHide, tipRows,
    PACK, CFG, vocab, stoi, LAST, getModel, ids,
    S, set, subscribe, figure, start, ablation, get ctx() { return ctx; },
    append, backspace, replaceAt, cutAfter, setPrompt, canAppend, shape, draw,
    tok, vec, maxAbs, robustMax, wordMenu, promptRow, closeMenu, refocus,
  };
})();
