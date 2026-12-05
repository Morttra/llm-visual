/* Start-up: fill in the numbers that come from the model itself and draw everything once. */
(() => {
  'use strict';
  const { PACK, CFG, fmt, $$ } = App;
  const spec = {
    vocab: CFG.vocab, layers: CFG.n_layer, heads: CFG.n_layer * CFG.n_head, params: fmt.int(PACK.train.params),
    d: CFG.d_model, dh: CFG.d_model / CFG.n_head, dmlp: CFG.d_mlp, ctx: CFG.n_ctx, steps: fmt.int(PACK.train.steps),
    hpl: CFG.n_head, batch: PACK.train.batch, ncks: PACK.checkpoints.length, nstories: fmt.int(PACK.train.n_train || 0),
    bparams: fmt.int(TB_PACK.train.params), bsteps: fmt.int(TB_PACK.train.steps),
  };
  for (const n of $$('[data-spec]')) if (spec[n.dataset.spec] !== undefined) n.textContent = spec[n.dataset.spec];
  App.spec = spec;
  App.setPrompt(App.PRESETS[0][1]);
  App.start();
})();
