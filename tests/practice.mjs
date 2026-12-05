// Drives the worksheet (section 6) and the practice tasks (section 15) in a real browser.
//   PLAYWRIGHT_FROM=/path/to/node_modules/ CHROME=/path/to/chrome node tests/practice.mjs [index.html]
import { createRequire } from 'module';
import path from 'path';
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const { chromium } = require('playwright');
const file = path.resolve(process.argv[2] || 'index.html');
const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, args: ['--no-sandbox'] });
let failed = 0, passed = 0;
const ok = (text, cond, detail) => { if (cond) passed++; else { failed++; console.log('  FAIL ' + text + (detail ? '   [' + detail + ']' : '')); } };

for (const width of [1280, 820, 390]) {
  const page = await browser.newPage({ viewport: { width, height: 900 } });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('file://' + file, { waitUntil: 'load' });
  await page.waitForTimeout(300);
  const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  const junk = (sel) => page.evaluate((s) => /NaN|undefined|null|\[object/.test(document.querySelector(s).textContent), sel);

  // ---------------- the worksheet
  await page.locator('#fig-paper').scrollIntoViewIfNeeded();
  for (let step = 0; step < 6; step++) {
    await page.click('#fig-paper [data-pk="step' + step + '"]');
    const n = await page.locator('#fig-paper .pm-b').count();
    ok(width + ': step ' + (step + 1) + ' has results to press', n >= 6, 'found ' + n);
    for (let c = 0; c < n; c++) await page.locator('#fig-paper .pm-b').nth(c).click();
    for (let t = 0; t < 3; t++) await page.locator('#fig-paper .tokrow button').nth(t).click();
    ok(width + ': step ' + (step + 1) + ' shows no broken text', !(await junk('#fig-paper')));
    ok(width + ': step ' + (step + 1) + ' does not make the page scroll sideways', (await overflow()) <= 0, String(await overflow()));
  }
  // change a number in X and see Q follow
  await page.click('#fig-paper [data-pk="step0"]');
  await page.locator('#fig-paper .pm-in').first().fill('2');
  const q = await page.evaluate(() => Array.from(document.querySelectorAll('#fig-paper .pp-term')[0].querySelectorAll('.pm-b')).map((b) => b.textContent));
  ok(width + ': changing X changes Q', q.join(' ') === '−2 2 1 0 1 1', q.join(' '));
  await page.locator('#fig-paper .pm-in').first().fill('');
  ok(width + ': an empty cell does not break the sheet', !(await junk('#fig-paper')));
  await page.click('#fig-paper button:has-text("First example")');
  // cover, reveal, uncover
  await page.check('#pp-cover');
  for (let step = 0; step < 6; step++) {
    await page.click('#fig-paper [data-pk="step' + step + '"]');
    const hidden = await page.locator('#fig-paper .pm-c.hid').count();
    ok(width + ': step ' + (step + 1) + ' is covered', hidden >= 6 && (await page.locator('#fig-paper .pp-work').textContent()).includes('Your turn'), 'hidden ' + hidden);
    await page.locator('#fig-paper .pm-c.hid .pm-b').last().click();
    const left = await page.locator('#fig-paper .pm-c.hid').count();
    ok(width + ': pressing a covered result shows it', left < hidden && !(await page.locator('#fig-paper .pp-work').textContent()).includes('Your turn'));
  }
  await page.uncheck('#pp-cover');
  ok(width + ': uncovering shows everything', (await page.locator('#fig-paper .pm-c.hid').count()) === 0);
  // new numbers, many times, on every step
  for (let k = 0; k < 24; k++) {
    await page.click('#fig-paper button:has-text("New numbers")');
    await page.click('#fig-paper [data-pk="step' + (k % 6) + '"]');
    if (await junk('#fig-paper')) { ok(width + ': new numbers, step ' + (k % 6 + 1), false, 'broken text'); break; }
  }
  ok(width + ': new numbers keep the page from scrolling sideways', (await overflow()) <= 0);
  await page.click('#fig-paper button:has-text("First example")');

  // ---------------- the worksheets of the older methods
  for (const id of ['fig-ngram', 'fig-tfidf', 'fig-skipgram']) {
    await page.locator('#' + id).scrollIntoViewIfNeeded();
    const steps = await page.locator('#' + id + ' .steps .step').count();
    for (let pass = 0; pass < 2; pass++) {
      for (let st = 0; st < steps; st++) {
        await page.click('#' + id + ' [data-pk="step' + st + '"]');
        const n = Math.min(14, await page.locator('#' + id + ' .pp-eq .pm-b').count());
        for (let c = 0; c < n; c++) await page.locator('#' + id + ' .pp-eq .pm-b').nth(c).click();
        if (await junk('#' + id)) ok(width + ': ' + id + ' step ' + (st + 1), false, 'broken text');
        if ((await overflow()) > 0) ok(width + ': ' + id + ' step ' + (st + 1) + ' fits the page', false, String(await overflow()));
      }
      if (id !== 'fig-skipgram') await page.selectOption('#' + id + ' select', String(1 - pass));   // the textbook's example, then back
    }
    ok(width + ': ' + id + ' ran through all ' + steps + ' steps twice', true);
  }
  await page.check('#ng-smooth');
  await page.click('#fig-ngram [data-pk="step2"]');
  ok(width + ': add-one smoothing leaves no zero in the table', (await page.locator('#fig-ngram .ct td.zero').count()) === 0);
  await page.uncheck('#ng-smooth');
  await page.fill('#fig-ngram textarea', 'a b\nb a');
  await page.fill('#fig-ngram .cl-in', 'a b zzz');
  await page.click('#fig-ngram [data-pk="step3"]');
  ok(width + ': typed sentences are counted, unknown words reported', (await page.locator('#fig-ngram .pp-work').textContent()).includes('zzz') && !(await junk('#fig-ngram')));
  await page.fill('#fig-ngram textarea', '');
  ok(width + ': an empty corpus does not break the n-gram sheet', !(await junk('#fig-ngram')));
  await page.selectOption('#fig-ngram select', '0');
  await page.locator('#fig-tfidf .cl-in').first().fill('goats goats goats');
  await page.click('#fig-tfidf [data-pk="tfraw"]'); await page.click('#fig-tfidf [data-pk="step1"]');
  ok(width + ': tf follows what is typed, as a raw count', (await page.locator('#fig-tfidf .ct td').first().textContent()) === '3');
  for (const x of await page.locator('#fig-tfidf .cl-in').all()) await x.fill('');
  ok(width + ': empty documents do not break the tf-idf sheet', !(await junk('#fig-tfidf')));
  await page.selectOption('#fig-tfidf select', '1');
  await page.click('#fig-tfidf [data-pk="tflog"]'); await page.click('#fig-tfidf [data-pk="step4"]');
  ok(width + ': the textbook example gives its cosine of 0.747', (await page.locator('#fig-tfidf .ct').textContent()).includes('0.747'));
  await page.selectOption('#fig-tfidf select', '0');
  for (let t = 0; t < 7; t++) { await page.locator('#fig-skipgram .pp-top .tokrow button').nth(t).click(); for (const L of [1, 3, 2]) await page.click('#fig-skipgram [data-pk="L' + L + '"]'); }
  await page.click('#fig-skipgram [data-pk="step1"]');
  for (let k = 0; k < 6; k++) await page.click('#fig-skipgram [data-pk="redraw"]');
  await page.click('#fig-skipgram button:has-text("Start again")');
  await page.click('#fig-skipgram [data-pk="step4"]');
  const lossBefore = await page.locator('#fig-skipgram .pp-work-h').textContent();
  for (let k = 0; k < 5; k++) await page.click('#fig-skipgram [data-pk="take"]');
  const lossAfter = await page.locator('#fig-skipgram .pp-work-h').textContent();
  ok(width + ': five steps of learning lower the loss', lossBefore.startsWith('Loss 1.924') && parseFloat(lossAfter.slice(5)) < 1.0, lossBefore + ' | ' + lossAfter);
  ok(width + ': the skip-gram sheet shows no broken text', !(await junk('#fig-skipgram')));
  await page.click('#fig-skipgram button:has-text("Start again")');
  // the word2vec that trains in the page
  await page.locator('#fig-w2v').scrollIntoViewIfNeeded();
  await page.evaluate(() => App.w2v.finish());
  await page.locator('#fig-w2v text[data-w="0"]').click();
  const nb = await page.locator('#fig-w2v .w2v-nb .tok').allTextContents();
  ok(width + ': after training, the nearest words to Kari are people', nb.length === 3 && nb.every((w) => ['Ola', 'Nora', 'Lars', 'Ida', 'Emil'].includes(w)), nb.join(' '));
  await page.click('#fig-w2v [data-pk="new"]'); await page.click('#fig-w2v [data-pk="play"]'); await page.waitForTimeout(250); await page.click('#fig-w2v [data-pk="play"]');
  ok(width + ': training can be started, paused and restarted', (await page.evaluate(() => App.w2v.state().seen)) > 0 && !(await junk('#fig-w2v')) && (await overflow()) <= 0);
  await page.evaluate(() => App.w2v.reset(1));
  // BERT
  await page.locator('#fig-bert').scrollIntoViewIfNeeded();
  for (let p = 0; p < 6; p++) {
    await page.selectOption('#fig-bert select', String(p));
    if (await junk('#fig-bert')) ok(width + ': BERT example ' + p, false, 'broken text');
  }
  await page.selectOption('#fig-bert select', '0');
  ok(width + ': BERT restores the hidden word from a later sentence', /BERT gives it 99\.\d%, the decoder 1\d\.\d%/.test(await page.locator('#fig-bert .hd-explain').textContent()), await page.locator('#fig-bert .hd-explain').textContent());
  const nt = await page.locator('#fig-bert .bt-row button').count();
  for (let t = 0; t < nt; t++) { await page.locator('#fig-bert .bt-row button').nth(t).click(); if (await junk('#fig-bert')) { ok(width + ': hiding token ' + t, false, 'broken text'); break; } }
  await page.click('#fig-bert [data-pk="mode-train"]');
  for (let k = 0; k < 12; k++) { await page.click('#fig-bert [data-pk="again"]'); if (await junk('#fig-bert')) { ok(width + ': masking as in training', false, 'broken text'); break; } }
  ok(width + ': masking as in training lists what was chosen', (await page.locator('#fig-bert .ct tbody tr').count()) >= 1 && (await overflow()) <= 0);
  await page.click('#fig-bert [data-pk="mode-one"]');

  // ---------------- every practice task, answered right through the page
  await page.locator('#fig-practice').scrollIntoViewIfNeeded();
  const ids = await page.evaluate(() => Object.keys(Quiz.T));
  for (const id of ids) {
    for (const seed of width === 1280 ? [11, 2222, 333333] : [4242]) {
      const t = await page.evaluate(([i, s]) => { App.practice.show(i, s); const k = Quiz.make(i, s); return { kind: k.kind, fields: k.fields, options: k.options, n: (k.items || k.pairs || []).length }; }, [id, seed]);
      if (t.kind === 'num') for (let i = 0; i < t.fields.length; i++) await page.fill('#qz-in-' + i, t.fields[i].ans.toFixed(t.fields[i].dec || 2).replace('.', seed % 2 ? ',' : '.'));
      else if (t.kind === 'single') await page.check('#qz-o' + t.options.findIndex((o) => o.ok));
      else if (t.kind === 'multi') { for (let i = 0; i < t.options.length; i++) if (t.options[i].ok) await page.check('#qz-o' + i); }
      else if (t.kind === 'order') {
        for (let guard = 0; guard < 40; guard++) {
          const a = await page.evaluate(() => App.practice.state().answer);
          const pos = a.findIndex((x, i) => i < a.length - 1 && x > a[i + 1]);
          if (pos < 0) break;
          await page.click('#fig-practice [data-qk="mv' + pos + 'd"]');
        }
      } else for (let i = 0; i < t.n; i++) await page.selectOption('#qz-m' + i, String(i));
      await page.click('#fig-practice [data-qk="check"]');
      const res = await page.locator('#fig-practice .qz-res').textContent();
      ok(width + ': task ' + id + ' (' + seed + ') is marked right', res.startsWith('Right. 1 of 1 point'), res);
      ok(width + ': task ' + id + ' shows no broken text', !(await junk('#fig-practice')));
      ok(width + ': task ' + id + ' fits the page', (await overflow()) <= 0, String(await overflow()));
    }
  }
  // wrong answers are marked wrong
  await page.evaluate(() => App.practice.show('wsum', 5));
  await page.fill('#qz-in-0', '99'); await page.fill('#qz-in-1', 'abc');
  await page.click('#fig-practice [data-qk="check"]');
  ok(width + ': a wrong number is marked wrong', (await page.locator('#fig-practice .qz-res').textContent()).startsWith('Not right. 0 of 1'));
  await page.evaluate(() => App.practice.show('m_qkv', 5));
  const opts = await page.evaluate(() => Quiz.make('m_qkv', 5).options.map((o) => o.ok));
  await page.check('#qz-o' + opts.indexOf(true)); await page.check('#qz-o' + opts.indexOf(false));
  await page.click('#fig-practice [data-qk="check"]');
  ok(width + ': a wrong tick cancels a right one', (await page.locator('#fig-practice .qz-res').textContent()).startsWith('Not right. 0 of 1'));
  // a whole set: answer nothing, skip through, see the result, start again
  for (const mode of ['mixed', 'calc', 'concept', 'more']) {
    await page.click('#fig-practice [data-qk="mode-' + mode + '"]');
    const n = await page.evaluate(() => App.practice.state().n);
    const want = { mixed: 12, calc: 8, concept: 8, more: 10 }[mode];
    ok(width + ': a ' + mode + ' set has ' + want + ' tasks', n === want, String(n));
    for (let i = 0; i < n; i++) await page.click('#fig-practice [data-qk="skip"]');
    ok(width + ': the ' + mode + ' set ends with a result', (await page.locator('#fig-practice .qz-sum-n').textContent()).startsWith('0 of ' + n));
    await page.click('#fig-practice [data-qk="again"]');
    ok(width + ': a new set starts at task 1', (await page.locator('#fig-practice .qz-prog').textContent()).startsWith('Task 1 of'));
  }
  ok(width + ': no errors in the console', errors.length === 0, errors.slice(0, 3).join(' | '));
  await page.close();
}
await browser.close();
console.log(passed + ' checks hold, ' + failed + ' fail');
process.exit(failed ? 1 : 0);
