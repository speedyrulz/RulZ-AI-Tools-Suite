# How the Tournament Works

It's a single-elimination bracket: every image that loses a match is out, and the last image standing is the champion. With *n* images there are always exactly *n − 1* matches.

## Pairing

Images are paired in order: 1 v 2, 3 v 4, 5 v 6, and so on. Images you add are sorted by folder and file name in natural order, so `photo 2` comes before `photo 10` (unless **Shuffle** is on). When every match in a round is done, the winners meet in the same order in the next round.

## Odd numbers and byes

If a round has an odd number of images, the last image **advances automatically** (a *bye*). In the next round that image goes **first**, so it faces the winner of the first match. The image left over at the end of that round gets the next bye. That keeps one image from getting a free pass every round.

### Example: 7 images

| Round | Matches |
|---|---|
| 1 | 1 v 2, 3 v 4, 5 v 6, and **7 gets a bye** |
| 2 | 7 v W(1,2), and W(3,4) v W(5,6) |
| 3 | The final between the two winners |

### Example: 10 images

| Round | Matches |
|---|---|
| 1 | 1v2, 3v4, 5v6, 7v8, 9v10 (five winners) |
| 2 | W(1,2) v W(3,4), W(5,6) v W(7,8), and **W(9,10) gets a bye** |
| 3 | The bye goes first: W(9,10) v the winner of the first round-2 match, and **the other round-2 winner gets a bye** |
| 4 | The final |

That's 9 matches for 10 images.

The status line at the bottom of the window shows the round, which match you're on, how many images are left, and who has the bye (when someone has one).

## Adding images mid-tournament

- Images you add **during** a tournament join the end of the current round.
- Images you add **after** a champion is decided challenge the champion.
- Images that are already in the tournament are skipped.

## When you can't choose

- **Decide later** (`↓` or `L`) puts the pair at the end of the round. An image with a bye keeps it. It is off for the round's last match.
- **Keep both** (`↑` or `B`) sends both images to the next round. They may meet again later. It is off in the final.

Neither touches a file or counts as a decided match, and **Undo** takes both back. The change is saved before it takes effect; if it can't be saved, the app says so and nothing changes.

## Standings

Once there is a champion, **Standings** (under **More** in the old look) shows how far every image got: the champion, the runner-up, then groups such as *Last 4* and *Last 8*. Images in one group went out in the same round and are **tied**: a knockout doesn't rank them. The number is how many images got at least that far, so it can also be *Last 3* or *Last 6*.

- **Copy to a folder** copies everything down to the group you choose, named `01 champion - sunset.png`, `02 runner-up - …`, `03 last 4 - …`. A file that is already there is never overwritten.
- **Save as CSV** saves the list with each image's place and where it is now.
- Recycled and deleted images are listed but can't be copied. If the app was closed in the middle of a pick, that image's place on disk may not be known; the app says so instead of guessing.

The matches are saved with your tournament, so the standings are complete after you resume. If part of it was played with a version before 1.11.0, the window says that earlier matches weren't recorded. The standings go when you close the app with a champion or start a new tournament, so copy or save them first.

## Undo

**Undo** (`Ctrl+Z` or `Backspace`) steps back one match at a time, up to 500 picks. With *Move to Losers folder* or *Leave in place*, it also puts the image back where it was. Images you added after the pick stay in the tournament. A pick that recycled or deleted its loser can't be undone, and neither can any pick before it, because the app can't bring that file back. If you deleted the image from the Losers folder yourself, the app asks whether to undo the pick without that image; earlier picks can then be undone as usual. See [Options and Settings](Image-Tournament-Options-and-Settings).

The undo history lasts until you close the app. After you resume a saved tournament, picks made before closing can't be undone (with *Move to Losers folder*, move the file back yourself).

## Saving and resuming

Progress is saved a moment after every pick, and when the app closes. If you close the app mid-tournament, it offers to resume the next time it starts.

| Question | Old look | New look | What it does |
|---|---|---|---|
| Resume your previous tournament? | **Yes** | **Resume** | Carries on where you were |
| | **No** | **Start over** | **Deletes the saved tournament.** Your images aren't touched. |
| | | Esc or the X | Keeps the saved tournament for later |
| Some images can't be found | **Yes** | **Resume without them** | Drops them from the bracket |
| | **No** | **Not now** | Keeps the saved tournament for later |

"For later" means the window opens empty and the saved tournament stays until you start a new one. Start the app again to be asked once more. If you add images meanwhile, the app asks before they replace it.

<details>
<summary>Missing images, crashes, failed saves and damaged files</summary>

- **Missing images:** they were moved or deleted outside the app, or are on a drive that isn't connected yet. Choose **No** (**Not now**), connect the drive and start the app again.
- **After a crash or a Windows shutdown:** if a pick had already moved, recycled or deleted its losing image but wasn't saved yet, resuming records that pick for you, so that image doesn't count as missing.
- **If saving fails** (another program, such as a backup or sync tool, holds the file, or the folder is read-only or full), the app keeps trying and tells you once: after three failed tries in a row, or when you close it with the last save failed.
- **Pictures sent to the app while these questions are open** (with *Send to* or a second launch) wait for your answer. If you resume, they join that tournament; otherwise they start a new one.
- **The saved tournament is never deleted without you choosing it.** If another program has the file open at start-up, it is left alone for the next start. If it is damaged, or was saved by a newer version of the app, it is kept next to it as `tournament.txt.unreadable-<date>` and the app tells you.

</details>
