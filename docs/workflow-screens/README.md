# The workflow screens

Approved by the owner on 2026-12-20, screen 8 on 2026-12-21. Stage 3 of `../workflow-pilot-plan.md` builds them. Names, prices and scores in them are
made up. Drawn at 1440 pixels wide; each has a dark and a light picture.

| Picture | Screen |
| --- | --- |
| `1-Main` | Set up a workflow |
| `2-Approve` | Approve the cost |
| `3-Runs` | All runs |
| `4-Run` | One run while it works |
| `5-Review` | Review the pictures |
| `6-Captions` | Review the captions |
| `7-Result` | The result |
| `8-Close` | Close anyway: a run that could not be stopped for certain, with the box that asks first |

They are built from the design guide's parts. Five were missing and are in the guide now: RunPath, RunSteps, PictureReview,
CaptionReview and TestGrid. `flow.css` is the stylesheet of the drawings, for layouts and the narrow widths; its `fl-` names are not
for the app, which takes the guide's `rz-` parts.

Not in the drawings, decided later: every step set to vast.ai shows its own box "What may be rented". The drawing shows it only
for training.
