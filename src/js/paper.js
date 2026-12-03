/* ---------------------------------------------------------------------------
   Attention with numbers small enough for paper. This is the arithmetic behind
   the worksheet in section 6 and the calculation tasks in "Exam practice".
   Nothing in here touches the page, so the tests can load it in Node.

   Convention, as in the matrix form of the textbooks: every token is a ROW.
   X is N×d, Q = X·W_Q, K = X·W_K, V = X·W_V, and

       Z = softmax( Q·Kᵀ ∕ √d_k + M ) · V

   with M the causal mask: 0 where a token may read, −∞ where it may not.
--------------------------------------------------------------------------- */
const Paper = (() => {
  'use strict';

  const mul = (A, B) => A.map((r) => B[0].map((_, c) => r.reduce((s, a, k) => s + a * B[k][c], 0)));
  const transpose = (A) => A[0].map((_, c) => A.map((r) => r[c]));
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const norm = (a) => Math.sqrt(dot(a, a));

  /** Softmax of one row. Entries of −∞ get a weight of exactly 0. */
  function softmax(row, temp = 1) {
    let m = -Infinity;
    for (const x of row) if (x > m) m = x;
    const e = row.map((x) => (x === -Infinity ? 0 : Math.exp((x - m) / temp)));
    const t = e.reduce((s, x) => s + x, 0);
    return e.map((x) => x / t);
  }

  const causalMask = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j > i ? -Infinity : 0)));

  /** One attention head, every intermediate table kept. */
  function head(X, WQ, WK, WV, causal = true) {
    const Q = mul(X, WQ), K = mul(X, WK), V = mul(X, WV);
    const dk = WQ[0].length, n = X.length;
    const S = mul(Q, transpose(K));                              // every query with every key
    const Sc = S.map((r) => r.map((x) => x / Math.sqrt(dk)));    // scaled
    const M = causal ? causalMask(n) : S.map((r) => r.map(() => 0));
    const Sm = Sc.map((r, i) => r.map((x, j) => x + M[i][j]));   // masked
    const A = Sm.map((r) => softmax(r));                         // attention matrix, each row sums to 1
    const Z = mul(A, V);                                         // each row: weighted sum of the values
    return { Q, K, V, dk, S, Sc, M, Sm, A, Z };
  }

  /** The example the worksheet opens with. */
  const DEFAULT = {
    tokens: ['Kari', 'likes', 'milk'],
    X: [[1, 0], [0, 1], [1, 2]],
    WQ: [[-1, 1], [1, 0]],
    WK: [[1, 2], [0, -1]],
    WV: [[2, 1], [-1, 1]],
  };

  /** A small seeded random generator (mulberry32), so tests can replay any task. */
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const pick = (r, arr) => arr[Math.floor(r() * arr.length)];
  const int = (r, lo, hi) => lo + Math.floor(r() * (hi - lo + 1));
  function shuffle(r, arr) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }

  /** Fresh numbers for the worksheet: small whole numbers, nothing degenerate, no row that puts everything on one token. */
  function randomSheet(r) {
    const det = (W) => W[0][0] * W[1][1] - W[0][1] * W[1][0];
    const W = () => [[pick(r, [-1, 0, 1, 2]), pick(r, [-1, 0, 1, 2])], [pick(r, [-1, 0, 1, 2]), pick(r, [-1, 0, 1, 2])]];
    for (let tries = 0; tries < 2000; tries++) {
      const X = [0, 1, 2].map(() => [pick(r, [0, 1, 2]), pick(r, [0, 1, 2])]);
      if (X.some((row) => !row[0] && !row[1])) continue;
      if (new Set(X.map(String)).size < 3) continue;
      const WQ = W(), WK = W(), WV = W();
      if (!det(WQ) || !det(WK) || !det(WV)) continue;
      if (String(WQ) === String(WK) || String(WQ) === String(WV) || String(WK) === String(WV)) continue;
      const h = head(X, WQ, WK, WV);
      if ([h.Q, h.K, h.V].flat(2).some((x) => Math.abs(x) > 4)) continue;
      if (new Set(h.V.map(String)).size < 3) continue;
      if (Math.max(...h.A[2]) > 0.9 || Math.max(...h.A[1]) > 0.9) continue;
      return { tokens: DEFAULT.tokens, X, WQ, WK, WV };
    }
    return JSON.parse(JSON.stringify(DEFAULT));
  }

  return { mul, transpose, dot, norm, softmax, causalMask, head, DEFAULT, rng, pick, int, shuffle, randomSheet };
})();
if (typeof module !== 'undefined') module.exports = Paper;
