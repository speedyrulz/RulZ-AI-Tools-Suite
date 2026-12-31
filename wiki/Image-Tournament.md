# RulZ Image Tournament

**RulZ Image Tournament** is a Windows app that finds your favorite image by single-elimination tournament. It shows two images at a time. You keep one, and the other is moved to a Losers folder (or recycled, deleted, or left alone). This repeats until one champion is left.

![A match side by side](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Image-Tournament/docs/screenshots/01-dark.png)

## Start here

| I want to… | Go to |
|---|---|
| Run the app for the first time | [Getting Started](Image-Tournament-Getting-Started) |
| Understand how pairing, byes and rounds work | [How the Tournament Works](Image-Tournament-How-the-Tournament-Works) |
| See every mouse action and shortcut | [Controls and Shortcuts](Image-Tournament-Controls-and-Shortcuts) |
| Compare two images closely (split view, zoom, pan) | [Comparing Images](Image-Tournament-Comparing-Images) |
| Choose what happens to the images that lose | [Options and Settings](Image-Tournament-Options-and-Settings) |
| Find out which file types work | [Supported Formats](Image-Tournament-Supported-Formats) |
| Fix a problem | [Troubleshooting and FAQ](Image-Tournament-Troubleshooting-and-FAQ) |
| Build or change the app | [Building from Source](Image-Tournament-Building-from-Source) |

## Highlights

- **Two at a time:** pick the one you like more. The winner stays, the loser goes to a Losers folder you can choose.
- **Any amount of images:** pick files, pick a folder, or drag images and folders into the window.
- **Side by side, split or flip view:** drag a divider between the two images, or hold `X` to swap them in the same spot.
- **Synced zoom and pan:** the mouse wheel zooms both images together, and dragging moves both, so you're always looking at the same spot in each.
- **Undo, and resume where you left off:** progress is saved a moment after every pick.
- **Dark and light looks:** black and red by default, or a white look if you prefer.
- **The new RulZ look, as a preview:** **Try the new UI** at the right end of the toolbar switches to it, and back. See [Controls and Shortcuts](Image-Tournament-Controls-and-Shortcuts#the-new-look-preview).

## Recent versions

| Version | What changed |
| --- | --- |
| 1.14.7 | The labels over the pictures (*Left*, *Right*, *Champion*) are in normal letters instead of capitals. |
| 1.14.6 | The highlight in the menus spans the whole width of the menu, and the whole row can be clicked. |
| 1.14.5 | **Fixes from an audit of the screens.** The Menu key or Shift+F10 opens an image's menu, so **Show in Explorer** and the copy commands no longer need a mouse. In the new look, Tab stays in the **Settings** or **Help** panel while it is open, and the Help panel and long messages scroll with the keyboard. One match is called *1 match*, and screen readers say the name of the **Losers folder** box. |
| 1.14.4 | Internal clean-up from an audit: unused code removed. Nothing looks or works differently. |
| 1.14.3 | **Fixes from an audit of the screens.** In the old look, the question about your previous tournament says that **No** deletes the saved tournament, and **Delete permanently** is the last choice in the Loser list, so the Down key no longer stops at its question on the way to **Leave in place**. The first question about dark or light says that the arrow keys choose, and the image area shows when it has the keyboard. |

<details>
<summary>Versions 1.8.5 to 1.14.2</summary>

| Version | What changed |
| --- | --- |
| 1.14.2 | **Fixes from an audit.** If the app or PC stops right after an **Undo**, no image is missing from the resumed tournament any more. Undo also works when you deleted the folder the image came from: it makes the folder again. In very large tournaments **Decide later** and **Keep both** use less memory. `uninstall.bat` also removes the saved results when you ask it to delete your data. |
| 1.14.1 | The license notices of the Lucide icons in the new look are complete and have the right years, in the README and the source code. The app itself is unchanged. |
| 1.14.0 | **Wins by group:** a second tab in the standings shows how often images of each folder, LoRA, model or sampler won, with a CSV file to save ([how](Image-Tournament-How-the-Tournament-Works#wins-by-group)). |
| 1.13.0 | **Quick cull:** before the first pick, see all images at once and click the ones that are clearly out. They only leave the tournament: no file is touched, and one Undo brings them all back ([how](Image-Tournament-How-the-Tournament-Works#quick-cull)). |
| 1.12.0 | **Generation settings:** press `I` to see the model, LoRAs, seed, steps, CFG, sampler, scheduler and prompt of each image, with the lines that differ marked. Read from PNG files made with ComfyUI or A1111/Forge ([how](Image-Tournament-Comparing-Images#generation-settings)). |
| 1.11.0 | **Standings:** see how far every image got once there is a champion. Copy the best ones to a folder, down to the group you choose, or save the list as CSV. |
| 1.10.0 | Can't choose? **Decide later** (`↓` or `L`) puts the pair at the end of the round, and **Keep both** (`↑` or `B`) sends both images to the next round. No file is touched, and Undo takes both back. |
| 1.9.0 | **Flip view:** press `X` to see one image at a time and hold `X` for the other one in exactly the same spot. **Hide names until there is a champion** takes file names and sizes out of the decision and shuffles the images. **Right-click** an image to show it in Explorer or copy it or its path. In the old look the new options are under **More**. |
| 1.8.8 | Undo no longer gets stuck on an image you deleted from the Losers folder yourself: the app offers to undo the pick without it, and earlier picks can be undone again. |
| 1.8.7 | Fixes from an audit. In the new look, closing the *Resume your previous tournament?* question with Esc or its X no longer deletes the saved tournament. A pick made while the images' drive is unplugged is no longer counted: the app tells you instead. Clearer messages for HEIC and AVIF photos without the Windows extension, and for a champion that was moved. `install.bat` works for user names with letters from another alphabet. |
| 1.8.6 | Uses less memory; every picture looks exactly the same. |
| 1.8.5 | Speed-ups for zooming, picks, saving and start; settled pictures and saved data are exactly the same. |

</details>

<details>
<summary>Older versions, and 1.8.6 and 1.8.5 in full</summary>

| Version | What changed |
| --- | --- |
| 1.8.6 | Uses less memory; every picture looks exactly the same. Opening a 24-megapixel PNG takes 155 MB at its highest instead of 395 MB, and JPG, BMP, JPEG XR, WebP and AVIF pictures need less too. In a tournament of six pictures of that size, the app peaks at about 560 MB instead of over 1 GB with PNGs, and at about 850 MB instead of 1.6 GB with WebPs. With pictures of about 105 megapixels or more, only one picture of the next pair may be loaded ahead, so memory stays closer to its limit; the other is loaded when its match comes up. |
| 1.8.5 | Speed-ups; settled pictures and saved data are exactly the same. Zooming, panning, resizing and dragging the divider are several times smoother, most of all on a 4K screen. The next pair is drawn while you look at this one, so it appears almost at once after a pick. Saving no longer holds up the window in large tournaments. **Resume** shows its pair sooner and checks for missing images faster, large photos open a bit faster, and after its first start the app shows the first pair a little sooner (it keeps a small `startup.profile` file with its settings for this). |
| 1.8.4 | For people who build the app: `tools\make_logo.py` makes only the logos and no longer replaces the app icon with an older design. The app itself is unchanged. |
| 1.8.3 | Speed-ups; nothing looks or works differently. The *Loading…* note and the drop hint no longer redraw both images underneath (about ten times faster to show). JPG, PNG and the other formats Windows opens directly load a bit faster, with exactly the same pixels. Resizing the window, switching themes or looks, and changing the page size do less repeated work, and options are only written to disk when one changed. The undo history no longer holds on to picks that can't be undone after a loser was recycled or deleted. |
| 1.8.2 | Fixes. Adding a folder with subfolders now also skips a Losers folder such as `..\Rejects` or `Losers\Round1`; earlier losers came back. An image that loses while a folder is being scanned, or whose file Undo just moved back, no longer returns as a missing image, and images sent to the app while it asks *Abandon the current tournament?* are kept. A file name with half an emoji no longer stops progress from being saved and the window from closing. Settings are no longer lost when another program holds the file for a moment at start-up. The window opens maximized again after it was closed while minimized, and the champion keeps its zoom when you switch looks. New look: correct sizes at start-up above 100% display scale, and small fixes to its settings and dialogs. `install.bat`, `uninstall.bat`, `launch.bat` and `build.ps1` handle folder and file names with `( )`, `&` and `[ ]`, and uninstalling can remove all saved data. |
| 1.8.1 | Testing without interrupting you, for Send to as well: when a coding agent tests the app, Send to Image Preparer says so, and the Preparer adds the champion without coming in front of your work. A test start while version 1.7 or older is open no longer waits 15 seconds and then says the window isn't responding: the open copy takes the pictures. |
| 1.8.0 | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| 1.7.0 | New look: **Page size** in Settings is now a slider from 75% to 110% in 5% steps, and the new look opens at 90% until you choose another size (it was 100%; 115% becomes 110%). Arrow keys, Page Up/Down, Home and End move it; the window is redrawn once you let go. |
| 1.6.0 | A preview of the new RulZ look: **Try the new UI** at the right end of the toolbar switches to it at once, and **Back to the old UI** in its Settings switches back; your tournament and options stay. The new look has a side bar with a progress ring, a header that says what happens to the image you don't keep, large **Keep left** / **Keep right** buttons, Settings and Help panels, a page size (90, 100 or 115%) and the app's own dialogs. The old look is unchanged and still opens by default. See [the new look](Image-Tournament-Controls-and-Shortcuts#the-new-look-preview). |
| 1.5.0 | When the tournament is decided, **Send to Image Preparer** beside **Show in Explorer** hands the champion to RulZ Image Preparer. Needs launcher 1.44.0 or newer, which asks first. See [Send to](Settings-and-Launcher-Updates#send-to). |
| 1.4.2 | Pictures sent to the app before its window appears (for example during the first-start *Choose your look* question) are kept even if the app is ended or crashes before the window opens: the next start adds them. If Windows shuts down or the app crashes right after a pick moved, recycled or deleted its losing image, resuming records that pick instead of asking about a missing image. A copy of the app started as administrator is now recognised by a normal launch, so the two can't both run and overwrite the saved tournament. |
| 1.4.1 | A second launch can no longer open a second window that overwrites the first one's saved tournament: pictures sent during the first-start *Choose your look* question now arrive, and if the open window doesn't respond for a minute the new launch says so instead. Picks no longer freeze the window while a large file moves to another drive or a network drive wakes up. If saving fails (another program holds the file, a read-only or full folder), the app keeps trying and tells you. After a Windows shutdown that another program cancels, the app finishes closing; your tournament is saved. |
| 1.4.0 | A saved tournament can no longer be lost at start-up. Pictures sent from a second launch while the *Resume?* question is open wait for your answer instead of overwriting the save. A save another program has open is left for the next start, and a damaged one is kept as `tournament.txt.unreadable-<date>` instead of being deleted. On network drives that can't tell files apart, the same file under two names no longer risks removing the winner. A picture that failed to open is tried again, Shift+`=` (`+` on US keyboards) zooms in, and pictures load faster. |
| 1.3.0 | New look: the same dark and light colours, fonts and keyboard focus outline as the launcher. Buttons, toggles and the checkbox are now rounded and drawn like the launcher's. The app has its own icon, a trophy. |
| 1.2.1 | The app now tells .NET it's built for .NET Framework 4.8, so Windows' accessibility improvements for screen readers and high-contrast mode are turned on, and long paths no longer depend on a workaround at start-up. Nothing else looks or works differently. |
| 1.2.0 | *Send to Recycle Bin* no longer deletes files for good that Windows can't recycle (network drives, most USB sticks, very long paths): they're left alone and the app tells you. Only one copy runs at a time, and a second launch hands its pictures to the open window. Undo uses far less memory and keeps pictures added after the pick; resuming asks before dropping missing pictures. Held-down keys and double-clicks no longer pick several times, the same file under two names can't remove the winner, hidden folders such as `$RECYCLE.BIN` are skipped, and paths over 260 characters work. Zooming and panning large pictures is faster. |
| 1.1.1 | Arrow and number keys no longer pick a winner while a drop-down is open; mouse-wheel zoom keeps working after clicking a checkbox; adding big folders doesn't freeze the window; images load faster. |
| 1.1.0 | A Light look next to the Dark one, and a *Choose your look* window on first launch. |

</details>

## Links

- [Latest release](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (Windows zip)
- [Source code](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Tournament)
- [Report a problem or suggest a feature](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- The source is under the MIT License. The RulZ name and logo are excluded; see [LOGO-NOTICE.md](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Tournament/LOGO-NOTICE.md).
