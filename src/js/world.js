/* ---------------------------------------------------------------------------
   The rules of the toy language, in JavaScript.

   Mirrors training/tinyworld.py. The page uses it to say what kind of decision
   the model faces at any point in a story (free choice, must-copy, must-know),
   to check generated stories for contradictions, and to compare the model's
   probabilities with the true ones.
--------------------------------------------------------------------------- */
const World = (() => {
  'use strict';
  let G = null, W = null, vocab = [], stoi = {};
  const REL_OF = { likes: 'drink', orders: 'drink', keeps: 'animal', feeds: 'animal' };
  const STATE_VERB = { drink: 'likes', animal: 'keeps' };
  const ACT_VERB = { drink: 'orders', animal: 'feeds' };

  function init(pack) {
    G = pack.groups; W = pack.world; vocab = pack.vocab;
    stoi = {}; vocab.forEach((w, i) => { stoi[w] = i; });
  }
  const values = (rel) => (rel === 'drink' ? G.drinks : G.animals);
  const groupOf = (w) => (G.names.includes(w) ? 'name' : G.verbs.includes(w) ? 'verb'
    : G.drinks.includes(w) ? 'drink' : G.animals.includes(w) ? 'animal' : 'special');

  function personDist(st) {
    const d = {}; let z = 0;
    for (const n of G.names) { d[n] = st.mentioned.includes(n) ? W.w_old : W.w_new; z += d[n]; }
    for (const n in d) d[n] /= z;
    return d;
  }
  function verbDist(st, name) {
    const d = {};
    for (const rel of ['drink', 'animal']) {
      if (st.known[name + '|' + rel] !== undefined) d[ACT_VERB[rel]] = 0.5;
      else { d[STATE_VERB[rel]] = 0.5 * W.p_state; d[ACT_VERB[rel]] = 0.5 * (1 - W.p_state); }
    }
    return d;
  }
  function valueDist(st, name, verb) {
    const rel = REL_OF[verb], vals = values(rel), key = name + '|' + rel;
    if (st.known[key] !== undefined) return { dist: { [st.known[key]]: 1 }, kind: 'recall' };
    const d = {};
    if (verb === ACT_VERB[rel]) {
      const fav = W.fav[rel][name];
      for (const v of vals) d[v] = v === fav ? W.p_fav : (1 - W.p_fav) / (vals.length - 1);
      return { dist: d, kind: 'prior', fav };
    }
    for (const v of vals) d[v] = 1 / vals.length;
    return { dist: d, kind: 'fact' };
  }

  /**
   * Read a story prefix (array of words, starting with <s>).
   * Returns what the rules say about the next token:
   *   { ok, kind, dist, name, verb, rel, fav, source, sentences, error, errorAt }
   * kind: name | verb | fact | recall | prior | dot | done
   * source: for a recall, the position of the word that has to be copied.
   */
  function analyse(words) {
    const st = { known: {}, where: {}, mentioned: [], nSent: 0 };
    const sentences = [];
    const bad = (msg, at) => ({ ok: false, error: msg, errorAt: at, sentences, state: st });
    if (words[0] !== '<s>') return bad('A story starts with <s>.', 0);
    let i = 1; const n = words.length;
    for (;;) {
      if (i === n) {
        const pEnd = st.nSent >= W.min_sent ? W.p_end : 0;
        const d = {};
        if (pEnd) d['<end>'] = pEnd;
        const pd = personDist(st);
        for (const k in pd) d[k] = pd[k] * (1 - pEnd);
        return { ok: true, kind: 'name', dist: d, sentences, state: st };
      }
      const name = words[i];
      if (name === '<end>') {
        if (i !== n - 1) return bad('Nothing can follow <end>.', i + 1);
        if (st.nSent < W.min_sent) return bad('A story has at least ' + W.min_sent + ' sentences.', i);
        return { ok: true, kind: 'done', dist: {}, sentences, state: st };
      }
      if (!G.names.includes(name)) return bad('A sentence starts with a name.', i);
      const vd = verbDist(st, name);
      if (i + 1 === n) return { ok: true, kind: 'verb', dist: vd, name, sentences, state: st };
      const verb = words[i + 1];
      if (!(verb in REL_OF)) return bad('A verb comes after the name.', i + 1);
      const rel = REL_OF[verb];
      if (!(verb in vd)) {
        return bad(`The story already said what ${name} ${STATE_VERB[rel]}, so the stories would say "${ACT_VERB[rel]}" here.`, i + 1);
      }
      const v = valueDist(st, name, verb);
      if (i + 2 === n) {
        return { ok: true, kind: v.kind, dist: v.dist, name, verb, rel, fav: v.fav,
          source: st.where[name + '|' + rel], sentences, state: st };
      }
      const val = words[i + 2];
      if (!values(rel).includes(val)) return bad(`"${verb}" is followed by ${rel === 'drink' ? 'a drink' : 'animals'}.`, i + 2);
      if (!(val in v.dist)) return bad(`This contradicts the story: ${name}'s ${rel === 'drink' ? 'drink is' : 'animals are'} ${st.known[name + '|' + rel]}.`, i + 2);
      sentences.push({ at: i, name, verb, rel, val, kind: v.kind, source: st.where[name + '|' + rel] });
      if (i + 3 === n) return { ok: true, kind: 'dot', dist: { '.': 1 }, name, verb, rel, sentences, state: st };
      if (words[i + 3] !== '.') return bad('A sentence ends with a full stop.', i + 3);
      if (st.known[name + '|' + rel] === undefined) { st.known[name + '|' + rel] = val; st.where[name + '|' + rel] = i + 2; }
      if (!st.mentioned.includes(name)) st.mentioned.push(name);
      st.nSent += 1;
      i += 4;
    }
  }

  /**
   * Check a finished or unfinished story for contradictions, sentence by sentence,
   * without stopping at the first problem. Used to score generated text.
   * Returns [{at, name, verb, rel, val, status}] with status:
   *   'fact' | 'recall-ok' | 'recall-wrong' | 'prior' | 'malformed'
   */
  function audit(words) {
    const known = {}; const out = [];
    let i = 1;
    while (i < words.length && words[i] !== '<end>') {
      const [name, verb, val, dot] = [words[i], words[i + 1], words[i + 2], words[i + 3]];
      if (val === undefined) break;                       // unfinished last sentence
      const rel = REL_OF[verb];
      const wellFormed = G.names.includes(name) && rel && values(rel).includes(val) && (dot === '.' || dot === undefined);
      if (!wellFormed) { out.push({ at: i, status: 'malformed' }); i += 4; continue; }
      const key = name + '|' + rel;
      let status;
      if (known[key] !== undefined) status = known[key] === val ? 'recall-ok' : 'recall-wrong';
      else { status = verb === ACT_VERB[rel] ? 'prior' : 'fact'; known[key] = val; }
      out.push({ at: i, name, verb, rel, val, status, expected: known[key] });
      i += 4;
    }
    return out;
  }

  return { init, analyse, audit, groupOf, values, REL_OF, STATE_VERB, ACT_VERB,
    get vocab() { return vocab; }, get stoi() { return stoi; }, get groups() { return G; }, get rules() { return W; } };
})();
if (typeof module !== 'undefined') module.exports = World;
