/* Byte-pair encoding, small enough to read. Used by the demo in section 2. */
const BPE = (() => {
  'use strict';
  const split = (text) => text.toLowerCase().split(/\s+/).filter(Boolean).map((w) => Array.from(w));

  /** Count every pair of neighbouring symbols. Ties go to the pair seen first. */
  function pairs(words) {
    const count = new Map();
    for (const w of words) for (let i = 0; i + 1 < w.length; i++) {
      const k = w[i] + '\u0000' + w[i + 1];
      count.set(k, (count.get(k) || 0) + 1);
    }
    let best = null, n = 0;
    for (const [k, c] of count) if (c > n) { best = k; n = c; }
    if (!best) return null;
    const [a, b] = best.split('\u0000');
    return { a, b, n, distinct: count.size };
  }

  /** Glue every neighbouring (a, b) into one symbol. */
  function merge(words, a, b) {
    return words.map((w) => {
      const out = [];
      for (let i = 0; i < w.length; i++) {
        if (i + 1 < w.length && w[i] === a && w[i + 1] === b) { out.push(a + b); i++; } else out.push(w[i]);
      }
      return out;
    });
  }

  /** Cut a new word into pieces using merges learned earlier, in the order they were learned. */
  function encode(word, merges) {
    let w = [Array.from(word.toLowerCase())];
    for (const m of merges) w = merge(w, m.a, m.b);
    return w[0];
  }

  const vocabOf = (words) => { const s = new Set(); for (const w of words) for (const x of w) s.add(x); return s; };
  const size = (words) => words.reduce((n, w) => n + w.length, 0);
  return { split, pairs, merge, encode, vocabOf, size };
})();
if (typeof module !== 'undefined') module.exports = BPE;
