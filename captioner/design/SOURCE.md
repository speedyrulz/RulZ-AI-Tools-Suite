# Where the design files come from

- `tokens.json` is a copy of the RulZ AI Tools design guide's `project/tokens.json` (speedyrulz/RulZ-Design-Guide),
  the same file Pose and Body Match 0.2.0 and Huggingface Manager 1.14.0 carry. Copied on **2026-12-19** for the new
  look (2.4.0): the new look reads its `comfortable-*` colours, sizes, radii and type. The old look does not use it:
  it keeps its own palette in `../theme.py`.
- `../../assets/mark.png` and `mark-light.png` (the R mark in the rail) are copied unchanged from Pose and Body Match,
  which took them from the guide's logos.
- The Lucide icon path data in `../ui/new/style.py` comes from lucide-react 0.544.0 (ISC licence, see
  `../../THIRD_PARTY_NOTICES.md`).

To update the new look, replace `tokens.json` with the newer guide copy; no colour of the new look is typed in Python.

## Logos

The RulZ name and logos are all rights reserved by speedyrulz. They are used here only to identify RulZ software and are
not under this repository's licence.
