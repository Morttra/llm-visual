// Drives the worksheet (section 6) and the practice tasks (section 13) in a real browser.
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

  // ---------------- every practice task, answered right through the page
  await page.locator('#fig-practice').scrollIntoViewIfNeeded();
  const ids = await page.evaluate(() => Object.keys(Quiz.T));
  for (const id of ids) {
    for (const seed of width === 1280 ? [11, 2222, 333333] : [4242]) {
      const t = await page.evaluate(([i, s]) => { App.practice.show(i, s); const k = Quiz.make(i, s); return { kind: k.kind, fields: k.fields, options: k.options, n: (k.items || k.pairs || []).length }; }, [id, seed]);
      if (t.kind === 'num') for (let i = 0; i < t.fields.length; i++) await page.fill('#qz-in-' + i, (Math.round(t.fields[i].ans * 100) / 100).toFixed(2).replace('.', seed % 2 ? ',' : '.'));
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
  for (const mode of ['mixed', 'calc', 'concept']) {
    await page.click('#fig-practice [data-qk="mode-' + mode + '"]');
    const n = await page.evaluate(() => App.practice.state().n);
    ok(width + ': a ' + mode + ' set has ' + (mode === 'mixed' ? 12 : 8) + ' tasks', n === (mode === 'mixed' ? 12 : 8), String(n));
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
