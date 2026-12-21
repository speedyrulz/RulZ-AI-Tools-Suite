# Where these files come from

The RulZ AI Tools design guide is the one source of the Workflows window's colours, type, sizes and component styles.

- `tokens.json` and `tokens.css` are byte-for-byte copies of RulZ AI Trainer's `apps/RulzTrainer/web/src/guide/`. On
  **2026-12-21** the guide's own `tokens.json` was the same as that copy. `tokens.css` is written from `tokens.json` by the
  Trainer's `web/scripts/guide-tokens.mjs`.
- `components.css` is the guide's `components/bundle.css`, unchanged, as it was on **2026-12-21**. It holds every part of the
  new look, the five that the workflow screens added (RunPath, RunSteps, PictureReview, CaptionReview, TestGrid) too.

These three files are the only ones in the window that may hold raw colour values: a test refuses them anywhere else in
`src/renderer/src/flow/`. To change a colour, a size or a part: change the guide first, then copy the files here again.
