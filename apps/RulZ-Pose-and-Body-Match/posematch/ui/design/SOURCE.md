# Where the design files come from

- `tokens.json` is a byte-for-byte copy of the RulZ AI Tools design guide's `tokens.json`, from
  `project/tokens.json` of the guide's repository (speedyrulz/RulZ-Design-Guide, commit
  `6e7b23b`). Copied on **2026-12-19** for the new look: it adds the guide's comfortable sizes,
  colours and type (the `comfortable-*` entries). Its `meta.synced` date is still **2026-11-16**;
  every value the 0.1 copy had (taken on 2026-12-07 from the suite's local copy of the guide) is
  unchanged.
- `../assets/mark.png`, `mark-light.png`, `logo.png` and `logo-light.png` were copied unchanged
  on 2026-12-07 from `guide\assets\Logos\` of the suite's local copy of the guide
  (`_research\trainer-ui-mocks\guide\`).
- `../assets/app-icon.ico` is the app's own icon (the same file as `assets/icon.ico`), added in 0.1.1.
- Lucide icon path data in `../theme.py` comes from lucide-react 0.544.0 (ISC licence, and
  MIT for the parts derived from Feather; both notices are in `THIRD_PARTY_NOTICES.md`), through
  the suite's `_research\trainer-ui-mocks\icons.js` and its `node_modules\lucide-react` package.

To update the look, replace `tokens.json` with the newer guide copy; no colour is typed in Python.
The old (compact) look reads the plain entries; the new look reads the `comfortable-*` ones in
their place (`theme.set_look`).

## Logos

The RulZ name and logos are all rights reserved by speedyrulz. They are used here only to
identify RulZ software and are not under this repository's licence.
