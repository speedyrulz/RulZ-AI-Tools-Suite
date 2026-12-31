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

## Quick cull

**Quick cull** (under **More** in the old look) shows all your images at once, so you can take out the ones that are clearly not good enough before you compare pairs.

- Click an image to mark it, or move with the arrow keys and press Space. Shift+click marks everything from the last one you clicked. Do it again to take a mark away.
- In a wide window, the image under the mouse is also shown large.
- **Remove images** takes the marked ones out of the tournament. At least two must stay.

**The images only leave the tournament. Their files stay where they are**, whatever the **Loser** setting says. **Undo** brings them all back in one step. The change is saved before it takes effect; if it can't be saved, the app says so and nothing changes.

It needs at least three images, and is there only before the first pick, and before you put off or keep a pair. It is off while a folder is still being searched. You can use it more than once; each time is one Undo step. Images you hand to the app while the window is open are added when it closes, without the ones you just removed. If you add a removed image again after that, it joins the tournament like any other.

## When you can't choose

- **Decide later** (`↓` or `L`) puts the pair at the end of the round. An image with a bye keeps it. It is off for the round's last match.
- **Keep both** (`↑` or `B`) sends both images to the next round. They may meet again later. It is off in the final.

Neither touches a file or counts as a decided match, and **Undo** takes both back. The change is saved before it takes effect; if it can't be saved, the app says so and nothing changes.

## Standings

Once there is a champion, **Standings** (under **More** in the old look) shows how far every image got: the champion, the runner-up, then groups such as *Last 4* and *Last 8*. Images in one group went out in the same round and are **tied**: a knockout doesn't rank them. The number is how many images got at least that far, so it can also be *Last 3* or *Last 6*.

- **Copy to a folder** copies everything down to the group you choose, named `01 champion - sunset.png`, `02 runner-up - …`, `03 last 4 - …`. A file that is already there is never overwritten.
- **Save as CSV** saves the list with each image's place and where it is now.
- Recycled and deleted images are listed but can't be copied. If the app was closed in the middle of a pick, that image's place on disk may not be known; the app says so instead of guessing.

Images you took out with Quick cull have no place, because they lost no match. The window tells how many there were; the CSV doesn't list them.

The matches are saved with your tournament, so the standings are complete after you resume. If part of it was played with a version before 1.11.0, the window says that earlier matches weren't recorded. The standings go when you close the app with a champion or start a new tournament, so copy or save them first.

## Wins by group

The second tab of the standings, **Wins by group**, helps you see what tends to win. Choose **Folder**, **LoRA**, **Model** or **Sampler**. Each line shows a name, a bar, the wins and matches (*Won 7 of 12*) and the win rate (*58%*).

**It is a hint, not a test.** In a knockout, strong images play more matches than weak ones, so one very good image can lift its whole group. Groups with fewer than 10 matches are marked *Too few to tell* and come last.

What counts:

- Only matches you decided. *Decide later* and *Keep both* don't count, and neither does a pick you undid.
- A match between two images of the same group says nothing about the group, so it isn't counted.
- **Folder** is where the image was before the tournament moved it. An image you add again from the Losers folder counts for its first folder. Two folders with the same name are shown with the folder above them; hover over one for its whole path.
- **LoRA:** an image counts for each LoRA that the other image doesn't have. The strength makes no difference. **No LoRA** stands for images whose settings name no LoRA, when they meet an image that has some.
- **Sampler** is the sampler only, without the scheduler.

Models, LoRAs and samplers come from the [generation settings](Image-Tournament-Comparing-Images#generation-settings) in PNG files. They are noted when you pick, so recycled and deleted losers still count. The window tells how many matches aren't counted, and why:

- an image's file has no settings, or they don't name the model or sampler
- the settings weren't recorded: the match was played with a version before 1.14.0, the app found the pick again after a crash, or the image or its settings couldn't be read

Such matches still count for the folders. Matches from before 1.11.0 weren't recorded at all, so they are missing on every list; the window says so.

**Save as CSV** on this tab saves the list that is shown.

## Undo

**Undo** (`Ctrl+Z` or `Backspace`) steps back one match at a time, up to 500 picks. With *Move to Losers folder* or *Leave in place*, it also puts the image back where it was. Images you added after the pick stay in the tournament. A pick that recycled or deleted its loser can't be undone, and neither can any pick before it, because the app can't bring that file back.

If you deleted the image from the Losers folder yourself, the app asks whether to undo the pick without that image; earlier picks can then be undone as usual. See [Options and Settings](Image-Tournament-Options-and-Settings).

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
