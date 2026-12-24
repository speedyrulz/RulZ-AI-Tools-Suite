# Backup and Restore

Since 2.6.0. The **Backup** card on the **Library** page saves your library in one zip file, and restores it.

## What is in a backup

Your names, albums, favourites, tags, face pictures and the rest of what RulZ found out.

## What is not in it

- **Your photos and videos.** Keep a copy of those too.
- Thumbnails. After a restore they are made again from your photos.
- The AI API key, and the AI settings.
- The undo list, and the settings of this PC (the look, the window, the backup settings).

## Make a backup

1. Click **Choose folder...** and pick a folder, best on another drive. **Open** shows it.
2. Click **Back up now**.

The file is named like `RulZ library backup 2026-12-24 1530.zip`. RulZ reads it back and checks it before it gets that name. It never overwrites another file. **Cancel** leaves nothing behind.

- **Back up every week** is off by default. It runs only while RulZ is open. If it fails, you see a warning and the card says so.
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

## The library is too damaged to open

1. Close RulZ. Copy your newest backup to another folder, so that no new backup can replace it.
2. Move `library.db` (and `library.db-wal` and `library.db-shm`, if they are there) out of the data folder.
3. Start RulZ and click **Restore from backup...** right away.

If you have no backup, keep the files you moved.
