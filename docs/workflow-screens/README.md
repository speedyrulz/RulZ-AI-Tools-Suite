# The workflow screens

Approved by the owner on 2026-12-20, screen 8 on 2026-12-21, screens 9 to 17 on 2026-12-25. Stage 3 of `../workflow-pilot-plan.md` builds the first eight,
stage 5 the others. Names, prices and scores in them are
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
| `9-RentSetup` | What may be rented, with every number the limit needs |
| `10-ApproveRent` | Approve the cost, with every number. Both take the place of what 1 and 2 show of a rental |
| `11-Ending` | Stopping: the files are compared with the machine first |
| `12-NoOffer` | No machine was found in time |
| `13-Unclear` | It is not known whether a machine was rented, with the box that asks before it is forgotten |
| `14-Missing` | A stopped machine with files that are not on this PC |
| `15-SaveFiles` | The cost before such a machine is started once more |
| `16-DeleteAnyway` | Delete it and the files that are only there |
| `17-LookFailed` | vast.ai could not be asked at the end |

They are built from the design guide's parts. Five were missing and are in the guide now: RunPath, RunSteps, PictureReview,
CaptionReview and TestGrid. `flow.css` is the stylesheet of the drawings, for layouts and the narrow widths; its `fl-` names are not
for the app, which takes the guide's `rz-` parts.

Not in the drawings, decided later: every step that rents a machine of its own shows its own box "What may be rented". So far that
is only the training: its test runs on the same machine.

Built in stage 5, in `src/renderer/src/flow` (`rent.ts` has the words, `screens/Machines.tsx` the panels and boxes of 13 to 16).
Where the drawings and the window differ:

- 3 says that a new workflow waits until the one that runs is done. There is no queue: it is refused, and you start it later.
- The spending limit starts empty. The drawing of 10 shows it after it was typed.
- What the window cannot know is not said, or said differently: how many reference photos there are, what the disk of a machine
  costs before one is offered, how many saves are on this PC, since when this PC was off, how far the comparing of files is.
- 9 says "vast.ai" for the test without a number of pictures: the test also makes pictures without the LoRA.
- 13 looks for the label the machine has on vast.ai, not for the key of the workflow.
- 15 says that a machine that was stopped before its hours were used up may run longer than 30 minutes.

To look at every state without a machine, open `flow.html` in a plain browser: `lena_v1` is 12, `noor_v1` 13, `ivo_v1` 14 to 16,
`tomas_v2` 17. `?machine=looking`, `asked`, `starting`, `running`, `held` or `ending` (11) shows the run that works in that phase,
and `?rent=no` or `?rent=old` a launcher or a Trainer that cannot rent.
