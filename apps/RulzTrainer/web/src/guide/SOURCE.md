# Where these files come from

The RulZ AI Tools design guide is the one source of the new UI's colours, type, sizes and shared component styles.

- `tokens.json` is a byte-for-byte copy of the guide's `tokens.json`, copied on **2026-12-18**.
- `tokens.css` is written from `tokens.json` by `web/scripts/guide-tokens.mjs`, laid out as the guide's own export
  (a test fails when the two disagree). Never edit it by hand.
- `components.css` holds the parts of the guide's `components/bundle.css` that the new UI uses, copied on **2026-12-18**:
  the first part is the 2026-12-06 copy with its rules in the order the app loads them; from `SectionIcon` to the end it
  is the guide's text unchanged.

To change a colour, a size or a shared component: change the guide first, then copy `tokens.json` here, run
`node scripts/guide-tokens.mjs`, copy the changed rules into `components.css`, and rebuild (`npm run build`).

The comfortable density (the `comfortable-*` tokens and the rules under `data-density="comfortable"`) is in the files
since 4.129.2 and switched on by `index.html` since 4.130.0, the release that brought the left rail.
