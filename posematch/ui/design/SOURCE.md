# Where the design files come from

- `tokens.json` is a byte-for-byte copy of the RulZ AI Tools design guide's `tokens.json`, taken
  from the local copy of the guide at
  `C:\coding\RulZ AI Tools\RulZ AI Tools Suite\_research\trainer-ui-mocks\guide\tokens.json`.
  Its `meta.synced` date is **2026-11-16**. Copied on **2026-12-07**, because the online guide
  answered "not found".
- `../assets/mark.png`, `mark-light.png`, `logo.png` and `logo-light.png` are copied unchanged
  from `guide\assets\Logos\` of the same folder.
- Lucide icon path data in `../theme.py` comes from lucide-react 0.544.0 (ISC licence), through
  the suite's `_research\trainer-ui-mocks\icons.js` and its `node_modules\lucide-react` package.

To update the look, replace `tokens.json` with the newer guide copy; no colour is typed in Python.

## Logos

The RulZ name and logos are all rights reserved by speedyrulz. They are used here only to
identify RulZ software and are not under this repository's licence.
