"""
TinyWorld: a toy language built so that a small transformer has to use
attention to predict it well.

A story is a handful of four-token sentences about people, what they like to
drink and which animals they keep:

    <s> Kari likes milk . Ola keeps goats . Kari orders milk . Ola feeds goats . <end>

Each relation has two verbs:

    drink    "likes"  (states it)      "orders"  (acts on it)
    animal   "keeps"  (states it)      "feeds"   (acts on it)

The rules that make it interesting:

  1. Stories are consistent. Once the story has said what Kari drinks, later
     sentences about her drink use "orders" and must name the same drink. The
     only way to get that word right is to look back in the context and copy
     it. That is the job attention does.
  2. A drink or animal stated with "likes" / "keeps" is drawn uniformly at
     random, so it cannot be memorised.
  3. Sometimes a story says "orders" / "feeds" without having stated the fact
     first. Then the word follows a fixed "world prior": each person has a
     usual drink and usual animals, chosen 80 % of the time. That is knowledge
     the model can only store in its weights.

Because the generator is a small state machine, the exact probability of every
next token is known (`next_dist`). We use that to measure how close the trained
model gets to the best possible predictor.
"""
from __future__ import annotations
import random

NAMES = ["Kari", "Ola", "Nora", "Lars", "Ida", "Emil"]
DRINKS = ["tea", "coffee", "milk", "juice", "water", "cocoa"]
ANIMALS = ["hens", "goats", "sheep", "bees", "ducks", "pigs"]
VERBS = ["likes", "orders", "keeps", "feeds"]
SPECIAL = ["<s>", "<end>", "."]

VOCAB = SPECIAL + NAMES + VERBS + DRINKS + ANIMALS
STOI = {w: i for i, w in enumerate(VOCAB)}
BOS, END, DOT = STOI["<s>"], STOI["<end>"], STOI["."]

VALUES = {"drink": DRINKS, "animal": ANIMALS}
REL_OF = {"likes": "drink", "orders": "drink", "keeps": "animal", "feeds": "animal"}
RECALL_VERBS = ("orders", "feeds")

# The world prior: what each person "usually" has when the story does not say.
FAV = {
    "drink": dict(zip(NAMES, DRINKS)),      # Kari tea, Ola coffee, Nora milk, ...
    "animal": dict(zip(NAMES, ANIMALS)),    # Kari hens, Ola goats, Nora sheep, ...
}
P_FAV = 0.8               # probability of the usual value at an unsupported "orders"/"feeds"

MIN_SENT = 2
P_END = 0.2               # chance of stopping after each sentence once MIN_SENT is reached
W_OLD, W_NEW = 2.0, 1.0   # a person already in the story is twice as likely to come up again
P_STATE = 0.8             # if the story has not said it yet: state it (else act on it, from the prior)
STATE_VERB = {"drink": "likes", "animal": "keeps"}
ACT_VERB = {"drink": "orders", "animal": "feeds"}

N_CTX = 32                # the model reads at most this many tokens; longer stories are cut off


class State:
    """Everything the generator needs to know about the story so far."""

    def __init__(self):
        self.known = {}       # (name, relation) -> value
        self.mentioned = []   # names in order of first mention
        self.n_sent = 0

    def add(self, name, rel, val):
        self.known[(name, rel)] = val
        if name not in self.mentioned:
            self.mentioned.append(name)
        self.n_sent += 1


def _person_dist(st: State) -> dict[str, float]:
    w = {n: (W_OLD if n in st.mentioned else W_NEW) for n in NAMES}
    z = sum(w.values())
    return {n: v / z for n, v in w.items()}


def _verb_dist(st: State, name: str) -> dict[str, float]:
    d = {}
    for rel in ("drink", "animal"):                 # the two relations are equally likely
        if (name, rel) in st.known:
            d[ACT_VERB[rel]] = 0.5
        else:
            d[STATE_VERB[rel]] = 0.5 * P_STATE
            d[ACT_VERB[rel]] = 0.5 * (1 - P_STATE)
    return d


def _value_dist(st: State, name: str, verb: str) -> tuple[dict[str, float], str]:
    rel = REL_OF[verb]
    vals = VALUES[rel]
    if (name, rel) in st.known:                     # already said: no freedom, must be copied
        return {st.known[(name, rel)]: 1.0}, "recall"
    if verb in RECALL_VERBS:                        # not said: the world prior decides
        fav = FAV[rel][name]
        return {v: (P_FAV if v == fav else (1 - P_FAV) / (len(vals) - 1)) for v in vals}, "prior"
    return {v: 1 / len(vals) for v in vals}, "fact"  # a new fact: anything goes


def _draw(rng: random.Random, dist: dict[str, float]) -> str:
    r, acc = rng.random(), 0.0
    for k, p in dist.items():
        acc += p
        if r < acc:
            return k
    return k


def sample_story(rng: random.Random, max_sent: int = 10**9) -> list[str]:
    st, out = State(), ["<s>"]
    while True:
        if st.n_sent >= max_sent or (st.n_sent >= MIN_SENT and rng.random() < P_END):
            out.append("<end>")
            return out
        name = _draw(rng, _person_dist(st))
        verb = _draw(rng, _verb_dist(st, name))
        val = _draw(rng, _value_dist(st, name, verb)[0])
        out += [name, verb, val, "."]
        st.add(name, REL_OF[verb], val)


def next_dist(prefix: list[str]) -> tuple[dict[str, float], str]:
    """Exact next-token distribution after a (grammatical) prefix.

    Returns (distribution, kind), where kind names the sort of decision:
      name / verb / dot   - grammar
      fact                - free choice of a new value
      recall              - must be copied from the context
      prior               - must come from knowledge in the weights
    Raises ValueError if the prefix is not something the grammar can produce.
    """
    if not prefix or prefix[0] != "<s>":
        raise ValueError("a story starts with <s>")
    st = State()
    i, n = 1, len(prefix)
    while True:
        if i == n:                                   # at a sentence boundary
            p_end = P_END if st.n_sent >= MIN_SENT else 0.0
            d = {"<end>": p_end} if p_end else {}
            for k, p in _person_dist(st).items():
                d[k] = p * (1 - p_end)
            return d, "name"
        name = prefix[i]
        if name not in NAMES:
            raise ValueError(f"expected a name at position {i}, got {name!r}")
        vd = _verb_dist(st, name)
        if i + 1 == n:
            return vd, "verb"
        verb = prefix[i + 1]
        if verb not in vd:
            raise ValueError(f"{verb!r} at position {i + 1} does not fit the story")
        vdist, kind = _value_dist(st, name, verb)
        if i + 2 == n:
            return vdist, kind
        val = prefix[i + 2]
        if val not in vdist:
            raise ValueError(f"{val!r} at position {i + 2} does not fit the story")
        if i + 3 == n:
            return {".": 1.0}, "dot"
        if prefix[i + 3] != ".":
            raise ValueError(f"expected '.' at position {i + 3}")
        st.add(name, REL_OF[verb], val)
        i += 4


def encode(words: list[str]) -> list[int]:
    return [STOI[w] for w in words]


def decode(ids) -> list[str]:
    return [VOCAB[int(i)] for i in ids]


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(8):
        print(" ".join(sample_story(rng)))
    lens, kinds, distract = [], {}, [0, 0]
    for _ in range(20000):
        s = sample_story(rng)
        lens.append(len(s))
        s = s[: N_CTX + 1]
        for t in range(1, len(s)):
            d, kind = next_dist(s[:t])
            assert s[t] in d and abs(sum(d.values()) - 1) < 1e-9, (s, t, d)
            kinds[kind] = kinds.get(kind, 0) + 1
            if kind == "recall":
                # does the context hold another value of the same category?
                cat = VALUES[REL_OF[s[t - 1]]]
                others = {w for w in s[:t] if w in cat and w != s[t]}
                distract[0] += bool(others); distract[1] += 1
    tot = sum(kinds.values())
    print("vocab", len(VOCAB), "| mean story length", sum(lens) / len(lens),
          "| longer than context:", sum(l > N_CTX for l in lens) / len(lens))
    print("decision kinds:", {k: round(v / tot, 3) for k, v in sorted(kinds.items())})
    print("recall slots with a same-category distractor in context: %.2f" % (distract[0] / distract[1]))
