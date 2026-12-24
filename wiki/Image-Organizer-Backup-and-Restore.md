# Backup and Restore

Since 2.7.0. The **Backup** card on the **Library** page saves your library in one zip file, and restores it.

## What is in a backup

Your names, birthdays, your own dates, albums, favourites, tags, face pictures and the rest of what RulZ found out.

## What is not in it

- **Your photos and videos.** Keep a copy of those too.
- Thumbnails. After a restore they are made again from your photos.
- The AI API key, and the AI settings.
- The undo list, and the settings of this PC (the look, the window, the backup settings).

## Make a backup

1. Click **Choose folder...** and pick a folder, best on another drive. **Open** shows it.
2. Click **Back up now**.

The file is named like `RulZ library backup 2026-12-24 1530.zip`. RulZ reads it back and checks it before it gets that name. It never overwrites another file. **Cancel** in the sidebar leaves nothing behind.

- **Back up every week** is off by default. A backup is due 7 days after the last one that worked. It runs only while RulZ is open, and not while the library has no photos. If it can't be made, the card says why.
- **Keep the last** sets how many backups stay (1 to 50, 5 by default). After a new backup, older ones of this library are deleted. Backups of another PC in the same folder are left alone.
- The card shows when the last backup was made.

## Restore

1. Click **Restore from backup...** and pick a backup file.
2. RulZ shows its date and how many photos and people it has, and asks first.
3. RulZ checks the whole file, then restarts to finish.

**Your library as it is now is replaced.** Your photos are not touched. You can't restore while an AI job, a copy, an export or another job runs or waits. A running scan is stopped first. A backup made by a newer version of RulZ is refused: update RulZ first.

## After a restore

RulZ does not scan by itself. It shows **Your library was restored**, with how many photos of each folder it found.

- **Find folder...** for a folder that moved, for example on a new PC. See [a folder moved](Image-Organizer-Library-and-Scanning#a-folder-moved).
- **Scan now** when the folders are right. Thumbnails are made again after the scan. **Pause** stops this, and it carries on later.
- **Later** to wait.

`.xmp` sidecars that RulZ rewrote after that backup was made are left alone, as if another program had changed them.

## The library from before

It is kept in a folder named `before-restore-...` in the library data folder (`%LOCALAPPDATA%\RulZ Image Organizer`). RulZ never removes these folders, and they take space. Delete them yourself when you no longer need them.

## The library is damaged

When RulZ starts and finds its library file damaged, it shows **Your library is damaged**.

1. Click **Restore from backup...** and pick a backup. (**Close RulZ** leaves everything as it is.)
2. Check the date and counts, then click **Restore**.

The damaged library is kept in a `before-restore-...` folder. Your photos are not touched.

If you have no backup, move `library.db` (and `library.db-wal` and `library.db-shm`, if they are there) out of the data folder and start RulZ again. It starts with an empty library. Keep the files you moved.
