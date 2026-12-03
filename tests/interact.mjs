// Drive the built page in headless Chrome: press every kind of control, at several
// screen widths, and fail on any script error, console error or sideways page overflow.
//   node tests/interact.mjs [path-to-index.html]
//
// Needs Playwright:  npm install playwright && npx playwright install chromium
// (PLAYWRIGHT_FROM and CHROME can point at an existing installation instead.)
import { createRequire } from 'module';
import path from 'path';
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const { chromium } = require('playwright');

const file = path.resolve(process.argv[2] || 'index.html');
const browser = await chromium.launch(process.env.CHROME ? { executablePath: process.env.CHROME, args: ['--no-sandbox'] } : {});
const problems = [];
const note = (m) => { problems.push(m); console.log('  PROBLEM: ' + m); };

async function run(width, height, scheme, label) {
  console.log(`\n== ${label} (${width}x${height}, ${scheme})`);
  const page = await browser.newPage({ viewport: { width, height }, colorScheme: scheme });
  page.on('console', (m) => { if (m.type() === 'error') note(`[${label}] console: ${m.text()}`); });
  page.on('pageerror', (e) => note(`[${label}] pageerror: ${e.message}\n${(e.stack || '').split('\n').slice(1, 4).join('\n')}`));
  await page.goto('file://' + file, { waitUntil: 'load' });
  await page.waitForTimeout(400);
  const step = async (name, fn) => {
    try { await fn(); await page.waitForTimeout(60); } catch (e) { note(`[${label}] step "${name}" failed: ${e.message.split('\n')[0]}`); }
  };
  const state = () => page.evaluate(() => ({ words: App.ctx.words.join(' '), top: App.vocab[App.ctx.top], p: App.ctx.next[App.ctx.top], off: [...App.S.off], ckpt: App.S.ckpt, pos: App.ctx.pos, layer: App.S.layer, head: App.S.head }));
  const overflow = async (where) => {
    const o = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth }));
    if (o.sw > o.iw + 1) note(`[${label}] page scrolls sideways ${where}: ${o.sw} > ${o.iw}`);
  };
  await overflow('at start');

  // ---- Figure 1: keyboard
  await step('start over', () => page.click('#fig-keyboard >> text=Start over'));
  for (const w of ['Kari', 'likes', 'milk', '.', 'Ola', 'likes', 'juice', '.', 'Kari', 'orders']) {
    await step('key ' + w, () => page.click(`#fig-keyboard .key:has(.key-w:text-is("${w}"))`));
  }
  let s = await state();
  if (s.words !== '<s> Kari likes milk . Ola likes juice . Kari orders') note(`[${label}] keyboard built "${s.words}"`);
  if (s.top !== 'milk' || s.p < 0.95) note(`[${label}] expected milk, got ${s.top} ${s.p}`);
  await step('take likeliest', () => page.click('#fig-keyboard >> text=Take the likeliest'));
  await step('let model pick', () => page.click('#fig-keyboard >> text=Let the model pick'));
  await step('undo x2', async () => { await page.click('#fig-keyboard .btn:text-is("Undo")'); await page.click('#fig-keyboard .btn:text-is("Undo")'); });
  await step('write to end', async () => { await page.click('#fig-keyboard >> text=Write to the end'); await page.waitForTimeout(1500); });
  // loading an example while the writer is still running must stop the writer
  await step('preset during writing', async () => { await page.selectOption('#pb-preset', '0'); await page.waitForTimeout(700); });
  s = await state(); if (s.words !== '<s> Kari likes milk . Ola likes juice . Kari orders') note(`[${label}] the writer kept going after an example was loaded: "${s.words}"`);
  await step('write to end again', async () => { await page.click('#fig-keyboard >> text=Write to the end'); await page.waitForFunction(() => !App.canAppend(), null, { timeout: 9000 }); });
  s = await state();
  console.log('  wrote: ' + s.words);
  // ---- prompt bar: presets and the word menu
  const nPresets = await page.evaluate(() => App.PRESETS.length);
  for (let i = 0; i < nPresets; i++) await step('preset ' + i, () => page.selectOption('#pb-preset', String(i)));
  await step('preset 0', () => page.selectOption('#pb-preset', '0'));
  await step('word menu swap', async () => {
    await page.click('#fig-keyboard .kb-prompt .tok:text-is("milk")');
    await page.click('.menu button:text-is("cocoa")');
  });
  s = await state();
  if (s.top !== 'cocoa') note(`[${label}] after swapping milk->cocoa the model says ${s.top}`);
  await step('word menu escape', async () => { await page.click('#fig-keyboard .kb-prompt .tok:text-is("Ola")'); await page.keyboard.press('Escape'); });
  if (await page.locator('.menu').count()) note(`[${label}] menu still open after Escape`);
  await step('word menu cut', async () => { await page.click('#fig-keyboard .kb-prompt .tok:text-is("juice")'); await page.click('.menu >> text=End the prompt here'); });
  await step('bar undo', () => page.click('#promptbar .btn:text-is("Undo")'));
  await step('preset 0', () => page.selectOption('#pb-preset', '0'));

  // ---- Figures 2-5
  await step('bpe merge', async () => { await page.click('#fig-bpe >> text=Merge the most frequent pair'); await page.click('#fig-bpe >> text=Do 5 merges'); await page.click('#fig-bpe >> text=Start again'); });
  await step('bpe type', async () => { await page.fill('#bpe-text', 'banana bandana banana band'); await page.click('#fig-bpe >> text=Do 5 merges'); await page.fill('#bpe-try', 'bandanas'); });
  await step('embedding pick', () => page.click('#fig-embed .emb-row:has(.emb-w:text-is("Ola"))'));
  await step('position pick', () => page.click('#fig-position .tok:text-is("milk")'));
  s = await state(); if (s.pos !== 3) note(`[${label}] picking milk gave pos ${s.pos}`);

  // ---- Figure 6: machine
  await step('machine pick column', () => page.click('#fig-machine .tk >> nth=5'));
  s = await state(); if (s.pos !== 5) note(`[${label}] machine pick gave pos ${s.pos}`);
  await step('machine pick last', () => page.click('#fig-machine .tk >> nth=10'));

  // ---- Figure 7: lookup toy
  await step('lookup presets', async () => { for (const t of ['Ola’s animals', 'Anything of Kari’s', 'Any drink', 'Nothing at all', 'Kari’s drink']) await page.click(`#fig-lookup .btn:text-is("${t}")`); });
  await step('lookup slider', () => page.fill('#lk-beta', '6'));
  await step('lookup drag', async () => {
    const b = await page.locator('#fig-lookup .lk-plane').boundingBox();
    await page.mouse.move(b.x + b.width * 0.7, b.y + b.height * 0.3); await page.mouse.down();
    await page.mouse.move(b.x + b.width * 0.3, b.y + b.height * 0.7, { steps: 5 }); await page.mouse.up();
  });
  await step('lookup keys', async () => { await page.focus('#fig-lookup .qhandle'); await page.keyboard.press('ArrowRight'); await page.keyboard.press('ArrowUp'); });

  // ---- Figure 8: head steps
  for (let i = 1; i <= 7; i++) await step('head step ' + i, () => page.click(`#fig-head .step >> nth=${i}`));
  await step('head all steps', () => page.click('#fig-head .step >> nth=0'));
  for (let i = 0; i < 4; i++) await step('head pick ' + i, () => page.click(`#fig-head .seg button >> nth=${i}`));
  await step('head reader', () => page.click('#fig-head .tokrow .tok >> nth=3'));
  await step('head row', () => page.click('#fig-head .hd-row >> nth=1'));
  await step('head reader last', () => page.click('#fig-head .tokrow .tok >> nth=10'));

  // ---- Figure 9: matrix
  for (let i = 0; i < 4; i++) await step('matrix card ' + i, () => page.click(`#fig-matrix .mx-card >> nth=${i}`));
  await step('head job button', () => page.click('#head-jobs .btn >> nth=3'));

  // ---- Figure 10: bench
  const nExp = await page.evaluate(() => App.EXPERIMENTS.length);
  for (let i = 0; i < nExp; i++) {
    await step('experiment ' + i, () => page.click(`#fig-bench .bn-x >> nth=${i}`));
    s = await state();
    console.log(`  exp ${i + 1}: "${s.words}" off=[${s.off}] -> ${s.top} ${(s.p * 100).toFixed(1)}%`);
  }
  await step('bench toggle parts', async () => { for (let i = 0; i < 6; i++) await page.click(`#fig-bench .part >> nth=${i}`); });
  s = await state(); if (s.off.length < 5) note(`[${label}] toggling parts gave off=${s.off}`);
  await step('restore via flag', () => page.click('#promptbar .pb-flag'));
  s = await state(); if (s.off.length) note(`[${label}] restore left off=${s.off}`);
  await step('experiment 0', () => page.click('#fig-bench .bn-x >> nth=0'));

  // ---- Figures 11-15
  await step('mlp layer', async () => { await page.click('#fig-mlp .seg button >> nth=0'); await page.click('#fig-mlp .seg button >> nth=1'); });
  await step('stream column', () => page.click('#fig-stream .tokrow .tok >> nth=3'));
  await step('readout preset', () => page.click('figure#fig-readout [data-preset]'));
  await step('readout sliders', async () => { await page.fill('#ro-temp', '2'); await page.fill('#ro-topk', '3'); await page.fill('#ro-topp', '0.8'); });
  await step('draw 100', () => page.click('#fig-readout >> text=Draw 100 tokens'));
  await step('stories', async () => { await page.click('#fig-story >> text=Write a story'); await page.click('#fig-story >> text=Write 50 and count'); });
  await step('readout reset', () => page.click('#fig-readout >> text=Reset the controls'));
  await step('temp zero', () => page.fill('#ro-temp', '0'));
  await step('readout reset', () => page.click('#fig-readout >> text=Reset the controls'));
  const nCk = await page.evaluate(() => App.PACK.checkpoints.length);
  for (let i = 0; i < nCk; i++) await step('checkpoint ' + i, () => page.fill('#tr-ck', String(i)));
  await step('checkpoint 0 full redraw', async () => { await page.fill('#tr-ck', '0'); await page.waitForTimeout(150); });
  await overflow('at checkpoint 0');
  await step('play training', async () => { await page.click('#fig-training >> text=Play training'); await page.waitForTimeout(1200); await page.click('#fig-training >> text=Pause'); });
  await step('back to trained', () => page.click('#fig-training >> text=Back to the trained model'));
  s = await state(); if (s.ckpt !== nCk - 1) note(`[${label}] back to trained left ckpt ${s.ckpt}`);

  // ---- a long prompt everywhere, then the questions
  await step('long story', () => page.evaluate(() => App.setPrompt('<s> Nora keeps bees . Lars likes juice . Nora likes water . Lars keeps pigs . Emil likes tea . Ida keeps hens . Nora orders water . Lars feeds')));
  s = await state(); console.log(`  long prompt (${s.words.split(' ').length} tokens) -> ${s.top} ${(s.p * 100).toFixed(1)}%`);
  await overflow('with a long prompt');
  await step('full context', () => page.evaluate(() => { while (App.canAppend()) App.append(App.stoi['.']); }));
  s = await state(); if (s.words.split(' ').length !== 32) note(`[${label}] context should stop at 32 tokens, has ${s.words.split(' ').length}`);
  await step('nonsense prompt', () => page.evaluate(() => App.setPrompt('<s> milk milk Kari . . orders <end>')));
  await step('empty prompt', () => page.evaluate(() => App.setPrompt('<s>')));
  await overflow('with an empty prompt');
  await step('open answers', async () => { const n = await page.locator('.qa details').count(); for (let i = 0; i < n; i++) await page.click(`.qa details >> nth=${i} >> summary`); });
  await step('preset 0', () => page.selectOption('#pb-preset', '0'));
  await overflow('at end');
  // anything clipped or zero-sized that should not be
  const empties = await page.evaluate(() => [...document.querySelectorAll('figure.fig .fig-body')].filter((b) => b.getBoundingClientRect().height < 40).map((b) => b.parentElement.id));
  if (empties.length) note(`[${label}] empty figures: ${empties}`);
  await page.close();
}

await run(1280, 900, 'light', 'desktop');
await run(390, 800, 'dark', 'phone');
await run(820, 1000, 'light', 'tablet');
await browser.close();
console.log(problems.length ? `\n${problems.length} problem(s)` : '\nall interactions ran clean');
process.exit(problems.length ? 1 : 0);
