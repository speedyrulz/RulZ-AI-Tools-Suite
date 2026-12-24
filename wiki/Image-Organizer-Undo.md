# Undo

Since 1.10.0, RulZ Image Organizer can undo your own changes to people, faces, favourites, dates, birthdays and albums.

## What you can undo

Press **Ctrl+Z** to undo your last change:

- naming or renaming a person, merging people, ungrouping a group, hiding or unhiding someone, and picking a profile photo
- a face you moved to someone, confirmed, said no to, marked "not a face" (or took back with **This is a face**), tagged by hand or removed
- an answer on the **Same person?** card, and a move in **Split...**
- a favourite you set or cleared
- a date you changed (several photos at once are one step), and a birthday you set, changed or removed
- albums you made, renamed, deleted, filled or emptied, or gave a cover
- [[names you imported|Image-Organizer-Exports-and-Sidecars#import-names]] from other photo programs: the whole import is one step, and people it made are removed again

A text box you are typing in keeps Ctrl+Z for its own text.

## The Undo button and the history

- The **Undo** button at the bottom of the sidebar shows your last change. Its arrow lists up to the last 50 changes; picking one undoes it and every change after it, newest first.
- After each change, a short message at the bottom of the window offers **Undo** too.
- The last 50 changes are kept with your library, so they can still be undone after RulZ restarts. There is no redo.
- While an edit's dialog is open, Undo waits and says "Finish the open dialog first."

## What is not undone

- Scans, **Apply and regroup**, adding or removing library folders, AI tagging and **Look for**, **Copy to folder**, [[removing duplicates|Image-Organizer-Duplicates]], **Move to Recycle Bin**, and [[exports and sidecars|Image-Organizer-Exports-and-Sidecars]] are not undone.
- **Remove them** for [missing photos](Image-Organizer-Library-and-Scanning#many-photos-are-missing) is not undone.
- [[Restoring a backup|Image-Organizer-Backup-and-Restore]] replaces the library. The undo list is empty afterwards.
- **Find folder...** is not undone either, but it keeps the list: earlier changes can still be undone after it.
- **Apply and regroup**, removing a folder, removing duplicates, moving photos to the Recycle Bin and updating RulZ clear the list, because older changes can no longer be undone safely after them. Undo waits while they run.

**Every update of RulZ clears the undo list.**

## Undo never overwrites newer changes

Before undoing anything, RulZ checks that nothing changed since. If a scan re-analyzed those photos, a photo file was replaced, a face was grouped into a person you made, or a photo or face was removed, it says so and undoes nothing. That change and the ones before it are then taken off the list. Nothing is ever partly undone.

## The one-time library update

The first time 1.10.0 opens a library made by an older version, it updates the library once so undo can work safely. This can take a few seconds on a large library; RulZ shows *Updating your library…* meanwhile.

- Before the update, RulZ keeps a copy of your library as it was: `library-before-1.10.0.db`, next to `library.db`. That copy is never overwritten.
- If the update didn't finish the first time, the next try also keeps a fresh copy, `library-before-1.10.0-2.db`.
- If the library can't be updated (for example, another program keeps it busy), RulZ still opens and works as before, with Undo turned off. Hover over the Undo button to see why.

## One RulZ per library

A library can be open in only one RulZ at a time. Starting a second one shows "RulZ Image Organizer is already open." and closes it.
