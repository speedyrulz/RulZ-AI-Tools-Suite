# Where the design files come from

- `tokens.json` is a copy of the RulZ AI Tools design guide's `tokens.json` (same content), from
  `project/tokens.json` of the guide's repository (speedyrulz/RulZ-Design-Guide, commit
  `21df29a`), copied on **2026-12-19** for the new look (0.12.0). The new look's colours, shadows
  and the accent's hover are read from its `comfortable-*` and plain entries when the app starts
  (`ui/new/style.py`); no colour of the new look is typed in Python. The old look does not read it.
- The Lucide icon paths in `ui/new/icons.py` are copied from lucide-react 0.544.0 (ISC licence),
  from the `node_modules/lucide-react` package of another app in the suite.

To update the new look, replace `tokens.json` with the guide's newer copy.
