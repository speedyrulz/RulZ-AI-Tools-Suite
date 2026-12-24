# Troubleshooting and FAQ

## Questions

### Does it change my images?
No. It never edits an image. It only moves, recycles or deletes the loser, depending on the **Loser** setting. With *Leave in place*, nothing on disk changes at all.

### I picked the wrong image. Can I undo?
Yes, press `Ctrl+Z`. With *Move to Losers folder* or *Leave in place*, the image is put back where it was. A pick that recycled or deleted its loser can't be undone, and neither can any pick before it. Restore recycled files from the Recycle Bin yourself. Undo also can't reach picks made before you last closed the app. See [Options and Settings](Image-Tournament-Options-and-Settings).

### What if I close the app halfway?
Your progress is saved a moment after every pick, and when the app closes. The next time you start the app, it offers to resume.

### I used *Send to* while the app was open. Did a second copy start?
No. Only one copy runs at a time. Starting it again (with *Send to*, a double-click, or files dropped on the `.exe`) brings the open window to the front and adds those images to its tournament.

<details>
<summary>More about a second start</summary>

- It works from the first start too, while the app asks which look you want. Images handed over then are kept on disk until they're in the saved tournament, so they aren't lost if the app is ended before its window appears.
- It also works when the open copy runs as administrator.
- If the open window doesn't respond for a minute (for example while it moves a very large file to another drive), the new launch says so instead of opening a second window: two windows would overwrite each other's saved tournament. Try again a moment later.

</details>

### Holding an arrow key or double-clicking doesn't pick again. Is that on purpose?
Yes. A pick needs a fresh key press or click, so a held-down key can't decide match after match, and the second click of a double-click (within a quarter of a second of a new pair appearing) is ignored. That also protects the **New Tournament** button that appears in the same place after the final.

### Does the order of the images matter?
Slightly. Images are paired in file-name order (or random order with **Shuffle**), so the first pairs are neighbors. After that, it's decided by who wins. See [How the Tournament Works](Image-Tournament-How-the-Tournament-Works).

### Many of my images are clearly bad. Must I compare them all?
No. Use [Quick cull](Image-Tournament-How-the-Tournament-Works#quick-cull) before the first pick to take them out in one go. Their files stay where they are.

### Can I find my top few, not only the single best?
Yes. Once there is a champion, [Standings](Image-Tournament-How-the-Tournament-Works#standings) shows how far every image got and copies the best ones to a folder. It isn't a strict ranking: a strong image can go out early against the champion. To rank more carefully, put the champion in a "keepers" folder and run the rest again.

### Can I see which model or LoRA wins most?
Yes, for PNG files that hold their generation settings. Open **Standings** once there is a champion and choose [Wins by group](Image-Tournament-How-the-Tournament-Works#wins-by-group). For other files, put the images of each model in a folder of their own and look at the wins by folder.

### Can I compare images from different folders?
Yes. Drag them all in together, or add them one batch at a time. With the default settings, each loser goes to a `Losers` folder next to its own image. Set the Losers box to a single full path to gather them all in one place.

## Problems

### "Couldn't open this image"
The file is damaged, or it's a format Windows can't read. For HEIC, HEIF and AVIF the message says an extension from the Microsoft Store is needed: the photo itself is probably fine. See [Supported Formats](Image-Tournament-Supported-Formats).

### The image looks rotated or flipped
Camera rotation is applied automatically. If it still looks wrong, the file's orientation tag may be missing or wrong, and other apps will show it the same way.

### "Couldn't handle the losing image" when I pick
The loser couldn't be moved or deleted. Usually the file is open in another program, is read-only, its folder isn't writable, or its drive isn't connected. **The pick isn't recorded**, so nothing is lost. Close whatever is using the file and pick again.

If the message says Windows can't put the image in the Recycle Bin, the image is on a drive without one (a network drive or USB stick), too big for it, has a path longer than 260 characters, or is on a drive whose Recycle Bin is turned off. Nothing was deleted. Choose *Move to Losers folder* for those images. See [Options and Settings](Image-Tournament-Options-and-Settings).

### "N of M images in your saved tournament can't be found"
When you resume, some images aren't where they were. (The new look's title is "N of M images can't be found".)

- **They're on a drive that isn't connected yet:** choose **No** (**Not now** in the new look), connect it and start the app again. The saved tournament is kept until you start a new one, and adding images asks before replacing it.
- **Go on without them:** choose **Yes** (**Resume without them**).

### "Delete permanently is still selected from last time"
You chose *Delete permanently* in an earlier session. The app checks once before it deletes anything in a new session. **No** (**Cancel** in the new look) switches to *Move to Losers folder*.

### "Couldn't move the image back" on undo
Something else now uses the original location, for example a file with the same name. Rename or move that file and try undo again. The message also appears while the drive with the Losers folder isn't connected.

### "Undo the pick without this image?"
The image that lost is no longer in the Losers folder, for example because you emptied it. **Yes** takes the pick back without that image, **No** keeps the pick.

### The **Send to Image Preparer** button is missing
It appears when the tournament is decided, and only if:

- the RulZ AI Tools Suite launcher 1.44.0 or newer has been started on this PC
- the champion isn't on a network path (`\\server\share`)
- the champion isn't a `.jpe`, `.jfif`, `.dib`, `.ico`, `.jxr` or `.wdp` file, which the launcher doesn't take

### "The champion's file could not be found"
The champion was moved, renamed or deleted after the tournament, or its drive isn't connected.

### An image won't appear when I add a folder
- It may be hidden, or in a hidden folder. Hidden files and folders are skipped.
- It may be in a subfolder. Turn on **Subfolders**.
- It may already be in the tournament.
- It may be inside the Losers folder, which is skipped when scanning subfolders.
- Its path may be longer than 260 characters while Windows long paths are off. Turn on the `LongPathsEnabled` setting (for example with Python's installer, "Disable path length limit"), then restart the app.
- Files whose names start with `._` are skipped. They're macOS resource files, not images.

### The window doesn't show the app's icon or the logo is missing
Rebuild with `build.ps1`. The logos and icon are built into the `.exe` when it's built. See [Building from Source](Image-Tournament-Building-from-Source).

### `launch.bat` says the build failed
Run `build.ps1` from PowerShell to see the full error. The build needs the C# compiler that ships with Windows at `C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe`. If you've removed .NET Framework 4.8, turn it back on in *Windows Features*.

### Something else
[Open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) with what you did, what you expected, and what happened. A screenshot helps.
