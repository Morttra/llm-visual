# Transformer teardown

An interactive page that explains how a transformer language model works, with a real (very small) model running inside it. Every number and attention pattern on the page is computed live in the browser. The emphasis is on attention and on the transformer block as a whole.

**Open it:** double-click `index.html`. It is one self-contained file: no server, no internet connection, nothing to install.

## What is on the page

1. The next-token keyboard: the model's whole job in one figure
2. Tokens, and byte-pair encoding you can step through
3. Embeddings and position vectors
4. The whole model in one picture: one column per token, attention lines between them
5. Attention: a soft lookup you can drag, one head step by step with real numbers, all heads as tables, and a test bench where you switch parts off
6. Attention on paper: one head with three tokens and two numbers per vector, in the matrix form of the textbooks. Every table is on screen, every result shows the sum behind it and the Excel formula for it; the numbers can be changed or covered
7. The MLP
8. The residual stream and layer normalisation
9. Logits, temperature, top-k, top-p, and whole stories written token by token
10. Training, with the model saved at 15 moments so you can watch attention form
11. How this compares to GPT-2 and GPT-3; encoder, decoder, encoder-decoder
12. Why retrieval-augmented generation works
13. BERT: a second real model of the same size, without the causal mask and trained to restore hidden tokens. Hide a token and compare what BERT and the decoder can say about it
14. Before the transformer: worksheets for a bigram model (counts, probabilities, add-one smoothing, perplexity), tf-idf (tf, idf, cosine ranking) and one training example of skip-gram with negative sampling, plus a word2vec that trains in the page
15. Exam practice: fill-in calculations with fresh numbers, multi-select with minus points, ordering, matching and figure reading, each with a worked solution. One kind of set is about BERT and the older methods
16. Sixteen self-check questions with short model answers
17. A one-page summary diagram and an English-Norwegian list of terms
18. Sources

Sections 1 to 5 and 7 to 12 tell the story with a real model. Sections 6 and 15 are the same material at the level of a written exam: small numbers worked by hand. Sections 13 and 14 are separate additions: BERT, and the methods that came before the transformer.

## The model

A decoder-only transformer in the style of GPT-2: 25 tokens, 48 numbers per vector, 2 layers, 2 attention heads per layer, 60,192 weights. It is trained on a toy language of four-token sentences such as `Kari likes milk . Ola keeps goats . Kari orders milk .`

The language is built so that the model needs attention. Stories never contradict themselves, so to continue `Kari orders` the model must find what the story said Kari likes and copy it. When the story says nothing, each person has a usual drink (80% of the time), which the model can only store in its weights. That gives a small, honest version of the two things a large model does: read from the prompt, and recall from training.

What the four heads do was measured, not assumed (`training/analyze.py`, `tests/claims.js`):

| Head | Job |
|---|---|
| 1.1 | Every word looks back at the name that began its sentence |
| 1.2 | A rough look at earlier drinks or animals of the right kind |
| 2.1 | From a name: what has already been said about this person |
| 2.2 | The lookup: finds the drink or animals marked with the same person |

Four models of this size were trained, with different random starts and slightly different settings. All learned the task, but only this one divides the work between its heads this cleanly, which is why it was chosen.

Section 13 has a second model, a small BERT: the same blocks without the causal mask and with one more token, `[MASK]`, 60,288 weights in all. It was trained for 8,000 steps on the same toy language to restore hidden tokens, with BERT's own recipe (15% of the tokens are chosen; of those, 80% are masked, 10% replaced by a random token and 10% left as they are). On 400 fresh stories it restored a hidden drink or animal in all 842 cases where another sentence of the story gives it away: 457 where that sentence comes before the gap and 385 where it comes only after it (`tests/classic.js`).

## Put it on GitHub Pages

```bash
cd LLMs_visualised
git init -b main
git add .
git commit -m "Transformer teardown"
```

Create an empty repository on github.com (no README, no licence), then:

```bash
git remote add origin https://github.com/<your-user>/<repo>.git
git push -u origin main
```

On GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch**, branch `main`, folder `/ (root)`, **Save**. After a minute the page is at `https://<your-user>.github.io/<repo>/`.

## Files

```
index.html          the page, everything inlined (built by build.py)
build.py            puts src/ together into index.html
src/
  index.html        the shell
  sections/         the text, one file per section
  css/              styles
  js/
    model.js        the transformer's forward pass in plain JavaScript (full, and one token at a time)
    world.js        the rules of the toy language
    bpe.js          byte-pair encoding for the demo in section 2
    paper.js        attention with small numbers: the arithmetic of the worksheet in section 6
    classic.js      n-grams, tf-idf, skip-gram and a small word2vec: the arithmetic of section 14
    quiz.js         the practice tasks of section 15: their text, numbers, answers and marking
    core.js         state, tooltips, shared drawing code
    figs-*.js       the figures (figs-paper.js draws the worksheet, figs-quiz.js the tasks, figs-bert.js, figs-classic.js and figs-w2v.js sections 13 and 14)
  weights.json      the trained weights, 15 checkpoints
  bert.json         the weights of the tiny BERT of section 13
  fonts/            Atkinson Hyperlegible Next and Mono (SIL Open Font License)
training/
  tinyworld.py      the toy language and its exact next-token probabilities
  model.py          the model in PyTorch
  train.py          training
  analyze.py        measures what each head does, with knock-outs
  export.py         writes src/weights.json
  train_bert.py     trains the tiny BERT (same blocks, no causal mask, masked language modelling)
  export_bert.py    writes src/bert.json
tests/
  parity.js         JavaScript model against PyTorch reference outputs
  claims.js         every statement the page makes about the model's behaviour
  paper.js          the worksheet and every practice task, recomputed a second way
  classic.js        n-grams and tf-idf against the textbook's worked numbers, the skip-gram update against numerical gradients, BERT against PyTorch and on fresh stories
  interact.mjs      presses every control in a headless browser
  practice.mjs      works the worksheet and answers every practice task in a headless browser
```

## Change or rebuild

Edit anything under `src/`, then:

```bash
python3 build.py
```

Run the checks (Node 18 or newer):

```bash
node tests/parity.js      # JavaScript model = PyTorch model
node tests/claims.js      # the page's statements about the model still hold
node tests/paper.js       # worksheet arithmetic and all practice tasks have the right answers
node tests/classic.js     # the older methods and the tiny BERT
```

`tests/interact.mjs` and `tests/practice.mjs` need Playwright (`npm install playwright && npx playwright install chromium`), then `node tests/interact.mjs` and `node tests/practice.mjs`.

To add a practice task, write a generator in `src/js/quiz.js` and a reference answer for it in `tests/paper.js`. `App.practice.show('wsum', 1)` in the browser console opens one particular task.

## Train it again

```bash
pip install -r training/requirements.txt
python3 training/train.py --out runs/main        # about 12 minutes on one CPU core
python3 training/analyze.py runs/main/ckpt_008000.pt
python3 training/export.py runs/main --out src/weights.json
python3 tests/parity.py runs/main                # new reference outputs for parity.js
python3 build.py
```

The BERT of section 13 is trained the same way (about 11 minutes):

```bash
python3 training/train_bert.py --out runs/bert
python3 training/export_bert.py runs/bert --out src/bert.json
python3 tests/parity_bert.py runs/bert           # new reference outputs for tests/classic.js
python3 build.py
```

With the same PyTorch version and one thread, the same seed gives the same weights. Otherwise you get a model that works equally well but whose heads may have taken on different jobs. In that case `node tests/claims.js` will tell you which statements on the page no longer hold, and the head descriptions at the top of `src/js/figs-attention.js` need rewriting from what `analyze.py` reports.
# llm-visual
